#!/usr/bin/env python3
"""
AI Order Entry Agent - LangChain + LangGraph version with proper tool calling,
structured extraction, and human-in-the-loop for missing data.

Fixes applied vs. previous version:
  1. TypedDict import was missing -> NameError at import time. Fixed.
  2. interrupt() does not raise a catchable exception when a checkpointer is
     attached; graph.invoke() returns normally with an "__interrupt__" key in
     the result. Rewrote run_agent()/evaluate() to check for that key instead
     of try/except on "GraphInterrupt".
  3. Removed the invalid `initial_state = None` + double-invoke pattern that
     discarded the resumed state.
  4. check_completeness_node now actually appends invalid fields (bad weight,
     bad dimensions format) to `missing_fields` instead of only logging a
     warning.
  5. Added a max-retry guard on the ask/extract loop to avoid infinite loops
     if the user's follow-up answer never resolves a missing field.
  6. tools_node now hands the whole state to ToolNode instead of a truncated
     single-message list.
"""

import io
import json
import logging
import re
import sys
from typing import Optional, List, Annotated, Literal, TypedDict
from email import policy
from email.parser import BytesParser

import pdfplumber
from pydantic import BaseModel, field_validator

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("agent.log"), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("OrderAgent")

# ---------------------------------------------------------------------------
# Pydantic model for shipment details (structured extraction)
# ---------------------------------------------------------------------------
class ShipmentDetails(BaseModel):
    sender_name: Optional[str] = None
    sender_address: Optional[str] = None
    recipient_name: Optional[str] = None
    recipient_address: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    weight_kg: Optional[float] = None
    dimensions_cm: Optional[str] = None
    service: Optional[str] = None

    @field_validator("weight_kg")
    @classmethod
    def weight_must_be_positive(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v <= 0:
            raise ValueError("weight must be positive")
        return v

    @field_validator("dimensions_cm")
    @classmethod
    def dimensions_format(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not re.match(r"^\d+x\d+x\d+$", v.strip()):
            raise ValueError("dimensions must be in LxWxH format (e.g. 30x20x15)")
        return v


class ExtractedShipmentDetails(BaseModel):
    """
    Lenient counterpart to ShipmentDetails, used ONLY for the raw structured
    extraction call. LLMs naturally return values like "30x20x15 cm" or
    "2.5 kg" - if we validate strictly at extraction time, one messy field
    causes the ENTIRE object to fail construction, silently discarding every
    other correctly-extracted field. Here we normalize instead of raising;
    strict validation happens later in check_completeness_node via
    ShipmentDetails, on a per-field basis.
    """
    sender_name: Optional[str] = None
    sender_address: Optional[str] = None
    recipient_name: Optional[str] = None
    recipient_address: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    weight_kg: Optional[float] = None
    dimensions_cm: Optional[str] = None
    service: Optional[str] = None

    @field_validator("weight_kg", mode="before")
    @classmethod
    def normalize_weight(cls, v):
        if v is None or isinstance(v, (int, float)):
            return v
        match = re.search(r"[\d.]+", str(v))
        return float(match.group()) if match else None

    @field_validator("dimensions_cm", mode="before")
    @classmethod
    def normalize_dimensions(cls, v):
        if v is None:
            return v
        s = str(v).strip().lower()
        s = re.sub(r"(centimeters?|cm|mm|in|inches)\b", "", s)
        s = s.replace(" ", "").replace("*", "x").replace("×", "x")
        # If it still doesn't match LxWxH after cleanup, leave as None rather
        # than raising - check_completeness_node will flag it as missing and
        # the user will be re-asked with a clear format hint.
        return s if re.match(r"^\d+x\d+x\d+$", s) else None

# ---------------------------------------------------------------------------
# Tool definition (called by LLM via ToolNode) - mocked shipment API
# ---------------------------------------------------------------------------
@tool
def create_shipment(
    sender_name: str,
    sender_address: str,
    recipient_name: str,
    recipient_address: str,
    origin: str,
    destination: str,
    weight_kg: float,
    dimensions_cm: str,
    service: str,
) -> str:
    """Create a shipment and return the tracking ID.
    Call this ONLY when all required fields are available:
    sender_name, recipient_name, origin, destination, weight_kg, dimensions_cm, service.
    """
    tracking_id = f"TRACK-{abs(hash(origin + destination + recipient_name)) % 1000000:06d}"
    logger.info(f"Shipment created: {tracking_id}")
    return f"Shipment created! Tracking ID: {tracking_id}"

tools = [create_shipment]

# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------
REQUIRED_FIELDS = [
    "sender_name",
    "recipient_name",
    "origin",
    "destination",
    "weight_kg",
    "dimensions_cm",
    "service",
]

MAX_FOLLOWUP_ROUNDS = 3


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    extracted_fields: dict          # accumulates extracted fields
    missing_fields: List[str]       # currently missing/invalid required fields
    followup_rounds: int            # guard against infinite ask/extract loops
    final_response: str             # set when shipment is created

# ---------------------------------------------------------------------------
# Shared LLM instances
# ---------------------------------------------------------------------------
extraction_llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(
    ExtractedShipmentDetails, method="function_calling"
)
agent_llm = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
def extract_fields_node(state: AgentState) -> AgentState:
    """Extract shipment details from the entire conversation."""
    logger.info("Extracting shipment details from conversation...")
    messages = state["messages"]
    try:
        details: ExtractedShipmentDetails = extraction_llm.invoke(messages)
    except Exception as e:
        logger.error(f"Structured extraction failed: {e}")
        details = ExtractedShipmentDetails()

    new_fields = details.model_dump()
    current = state["extracted_fields"]
    for k, v in new_fields.items():
        if v is not None:
            current[k] = v
    state["extracted_fields"] = current
    logger.info(f"Extracted fields: {current}")
    return state


def check_completeness_node(state: AgentState) -> AgentState:
    """Determine which required fields are still missing or invalid."""
    extracted = state["extracted_fields"]
    missing = []

    for field in REQUIRED_FIELDS:
        value = extracted.get(field)
        if value is None or (isinstance(value, str) and value.strip() == ""):
            missing.append(field)

    # Re-validate whatever fields ARE present. If validation fails (bad
    # weight, bad dimensions format, etc.) we now actually flag the
    # offending field(s) as missing instead of only logging a warning.
    try:
        ShipmentDetails(**extracted)
    except Exception as e:
        logger.warning(f"Validation warning: {e}")
        for err in getattr(e, "errors", lambda: [])():
            field_name = err.get("loc", [None])[0]
            if field_name and field_name not in missing:
                missing.append(field_name)
                # Drop the invalid value so it gets re-asked / re-extracted
                extracted.pop(field_name, None)

    state["missing_fields"] = missing
    logger.info(f"Missing fields: {missing}")
    return state


def ask_missing_data_node(state: AgentState) -> AgentState:
    """Ask the user for missing fields via an interrupt."""
    from langgraph.types import interrupt  # local import keeps top-level clean

    missing = state["missing_fields"]
    if len(missing) == 1:
        question = f"Could you please provide the {missing[0]}?"
    else:
        question = f"I still need the following details: {', '.join(missing)}. Could you please provide them?"

    state["messages"].append(AIMessage(content=question))
    state["followup_rounds"] = state.get("followup_rounds", 0) + 1

    # Pauses the graph. On resume, graph.invoke(Command(resume=answer), config)
    # causes this call to return `answer` directly (no exception involved).
    user_answer = interrupt(question)
    state["messages"].append(HumanMessage(content=user_answer))
    return state


def agent_node(state: AgentState) -> AgentState:
    """LLM node that may call the create_shipment tool."""
    fields = state["extracted_fields"]
    system_msg = SystemMessage(
        content=(
            "You are a shipping assistant. The user wants to create a shipment. "
            "Use the create_shipment function to finalize the order. "
            "Here are the details that have been collected:\n"
            f"{json.dumps(fields, indent=2)}\n"
            "Please call create_shipment with these values."
        )
    )
    response = agent_llm.invoke([system_msg] + state["messages"])
    state["messages"].append(response)
    return state


def tools_node(state: AgentState) -> AgentState:
    """Execute any tool calls the LLM requested."""
    tool_node = ToolNode(tools)
    result = tool_node.invoke({"messages": state["messages"]})
    # ToolNode returns only the newly produced tool messages
    state["messages"].extend(result["messages"])
    return state

# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------
def route_after_check(state: AgentState) -> Literal["ask_missing_data", "agent"]:
    if state["missing_fields"] and state.get("followup_rounds", 0) < MAX_FOLLOWUP_ROUNDS:
        return "ask_missing_data"
    if state["missing_fields"]:
        logger.warning(
            f"Giving up after {MAX_FOLLOWUP_ROUNDS} follow-up rounds; "
            f"still missing: {state['missing_fields']}"
        )
    return "agent"


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("extract_fields", extract_fields_node)
    builder.add_node("check_completeness", check_completeness_node)
    builder.add_node("ask_missing_data", ask_missing_data_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)

    builder.add_edge(START, "extract_fields")
    builder.add_edge("extract_fields", "check_completeness")
    builder.add_conditional_edges("check_completeness", route_after_check, {
        "ask_missing_data": "ask_missing_data",
        "agent": "agent",
    })
    builder.add_edge("ask_missing_data", "extract_fields")
    builder.add_conditional_edges("agent", route_after_agent, {
        "tools": "tools",
        END: END,
    })
    builder.add_edge("tools", "agent")

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)

# ---------------------------------------------------------------------------
# Email / PDF parser
# ---------------------------------------------------------------------------
def parse_email_and_pdf(eml_path: str) -> tuple[str, str]:
    with open(eml_path, "rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)

    body = ""
    pdf_text = ""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            filename = part.get_filename() or ""
            if content_type == "text/plain":
                charset = part.get_content_charset() or "utf-8"
                body += part.get_payload(decode=True).decode(charset, errors="replace")
            elif content_type == "application/pdf" or filename.lower().endswith(".pdf"):
                pdf_bytes = part.get_payload(decode=True)
                if not pdf_bytes:
                    continue
                with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            pdf_text += page_text + "\n"
    else:
        body = msg.get_payload(decode=True).decode(msg.get_content_charset() or "utf-8", errors="replace")
    return body.strip(), pdf_text.strip()

# ---------------------------------------------------------------------------
# Runner with correct interrupt handling
# ---------------------------------------------------------------------------
def _drive_graph(graph, initial_state, config, answers_iter=None, input_func=input):
    """
    Runs the graph to completion, transparently handling any number of
    human-in-the-loop pauses.

    If `answers_iter` is provided (used by evaluate()), follow-up answers are
    pulled from it. Otherwise, answers are read interactively via input_func.
    """
    result = graph.invoke(initial_state, config)

    while "__interrupt__" in result:
        question = result["__interrupt__"][0].value
        print(f"\n🤖 Agent: {question}")

        if answers_iter is not None:
            user_answer = next(answers_iter, None)
            if user_answer is None:
                logger.error(
                    "Graph asked a follow-up question but the test case had "
                    "no more canned answers. This usually means extraction "
                    "isn't picking up fields that ARE present in the input - "
                    f"unanswered question was: {question!r}"
                )
                break
        else:
            user_answer = input_func("You: ")

        result = graph.invoke(Command(resume=user_answer), config)

    return result


def run_agent(email_body: str, pdf_text: str, input_func=input):
    """Run the agent interactively."""
    graph = build_graph()
    config = {"configurable": {"thread_id": "1"}}

    initial_state = {
        "messages": [
            SystemMessage(content="You are an order entry assistant. Extract shipment details from the user's input."),
            HumanMessage(content=f"Email body:\n{email_body}\n\nPDF content:\n{pdf_text}"),
        ],
        "extracted_fields": {},
        "missing_fields": [],
        "followup_rounds": 0,
        "final_response": "",
    }

    final_state = _drive_graph(graph, initial_state, config, input_func=input_func)

    for msg in final_state["messages"]:
        if isinstance(msg, AIMessage) and "Tracking ID" in msg.content:
            print(f"\n✅ {msg.content}")

    return final_state

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate():
    """Run test cases and verify extraction accuracy and tool execution."""
    test_cases = [
        {
            "desc": "Complete data - no follow-up needed",
            "email_body": "Please ship the package. Details attached.",
            "pdf_text": (
                "Sender: Alice Smith\nSender Address: 123 Main St, NYC\n"
                "Recipient: Bob Jones\nRecipient Address: 456 High St, London\n"
                "Origin: New York, USA\nDestination: London, UK\n"
                "Weight: 2.5 kg\nDimensions: 30x20x15 cm\nService: Express"
            ),
            "user_answers": [],
            "expected_fields": {
                "sender_name": "Alice Smith",
                "recipient_name": "Bob Jones",
                "origin": "New York, USA",
                "destination": "London, UK",
                "weight_kg": 2.5,
                "dimensions_cm": "30x20x15",
                "service": "express",
            },
        },
        {
            "desc": "Missing weight and dimensions - one follow-up",
            "email_body": "Ship this order please",
            "pdf_text": (
                "Sender: Carol White\nRecipient: Dave Black\n"
                "Origin: Tokyo, JP\nDestination: Berlin, DE\n"
                "Service: Standard"
            ),
            "user_answers": ["weight 5 kg, dimensions 20x20x20 cm"],
            "expected_fields": {
                "sender_name": "Carol White",
                "recipient_name": "Dave Black",
                "origin": "Tokyo, JP",
                "destination": "Berlin, DE",
                "weight_kg": 5.0,
                "dimensions_cm": "20x20x20",
                "service": "standard",
            },
        },
        {
            "desc": "Invalid dimensions format triggers re-ask",
            "email_body": "Ship this order",
            "pdf_text": (
                "Sender: Eve Adams\nRecipient: Frank Lee\n"
                "Origin: Paris, FR\nDestination: Rome, IT\n"
                "Weight: 3 kg\nDimensions: 20x20\nService: Standard"
            ),
            "user_answers": ["dimensions are 20x20x20 cm"],
            "expected_fields": {
                "sender_name": "Eve Adams",
                "recipient_name": "Frank Lee",
                "origin": "Paris, FR",
                "destination": "Rome, IT",
                "weight_kg": 3.0,
                "dimensions_cm": "20x20x20",
                "service": "standard",
            },
        },
    ]

    for i, case in enumerate(test_cases):
        print(f"\n--- Test: {case['desc']} ---")
        graph = build_graph()
        config = {"configurable": {"thread_id": f"eval-{i}"}}

        initial_state = {
            "messages": [
                SystemMessage(content="Extract shipment details."),
                HumanMessage(content=f"Email:\n{case['email_body']}\n\nPDF:\n{case['pdf_text']}"),
            ],
            "extracted_fields": {},
            "missing_fields": [],
            "followup_rounds": 0,
            "final_response": "",
        }

        answers_iter = iter(case["user_answers"])
        final_state = _drive_graph(graph, initial_state, config, answers_iter=answers_iter)

        extracted = final_state["extracted_fields"]
        print("Extracted fields:", json.dumps(extracted, indent=2))

        score = 0
        for k, v in case["expected_fields"].items():
            actual = extracted.get(k)
            if actual is not None and str(actual).lower() == str(v).lower():
                score += 1
        print(f"Field accuracy: {score}/{len(case['expected_fields'])}")

        last_ai = [m for m in final_state["messages"] if isinstance(m, AIMessage) and "Tracking ID" in m.content]
        if last_ai:
            print(f"✅ Shipment created: {last_ai[0].content}")
        else:
            print("❌ No tracking ID found")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--eml", help="Path to .eml file")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.evaluate:
        evaluate()
    elif args.eml:
        body, pdf = parse_email_and_pdf(args.eml)
        run_agent(body, pdf)
    else:
        parser.print_help()
