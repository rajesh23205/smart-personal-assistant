import operator
from datetime import datetime
from typing import Annotated, Literal, TypedDict
from langgraph.runtime import Runtime
from database import save_reminder
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import (
    BaseModel,
    ValidationError,
    field_validator,
    model_validator,
)

load_dotenv()


# --------------------------------------------------
# LangChain Tool: Save reminder in SQLite
# --------------------------------------------------


@tool
def create_reminder_tool(task: str, reminder_date: str, reminder_time: str) -> str:
    """Create and save a reminder with a task, date, and time."""

    reminder_id = save_reminder(task, reminder_date, reminder_time)

    return f"Reminder created successfully. Reminder ID: {reminder_id}"


tools = [create_reminder_tool]

tool_node = ToolNode(tools)


# --------------------------------------------------
# Pydantic Models
# --------------------------------------------------


class AgentState(TypedDict):
    user_message: str
    intent: str
    response: str
    conversation_history: Annotated[list, operator.add]
    pending_action: str | None
    reminder_details: dict | None
    messages: Annotated[list, add_messages]


class IntentResponse(BaseModel):
    intent: Literal[
        "schedule_meeting",
        "create_reminder",
        "search_documents",
        "general_query",
        "clarification_required",
    ]


class ReminderDetails(BaseModel):
    task: str | None = None
    date: str | None = None
    time: str | None = None

    @field_validator("date")
    @classmethod
    def validate_date(cls, value):
        if value is None:
            return value

        reminder_date = datetime.strptime(value, "%Y-%m-%d").date()
        today = datetime.now().date()

        if reminder_date < today:
            raise ValueError("Reminder date cannot be in the past")

        return value

    @field_validator("time")
    @classmethod
    def validate_time(cls, value):
        if value is None:
            return value

        datetime.strptime(value, "%H:%M")

        return value

    @model_validator(mode="after")
    def validate_reminder_datetime(self):
        if self.date is None or self.time is None:
            return self

        reminder_datetime = datetime.strptime(
            f"{self.date} {self.time}", "%Y-%m-%d %H:%M"
        )

        current_datetime = datetime.now()

        if reminder_datetime < current_datetime:
            raise ValueError("Reminder date and time cannot be in the past")

        return self


# --------------------------------------------------
# Initialize LLM and Checkpointer
# --------------------------------------------------

llm = ChatOpenAI(model="gpt-4.1-mini")
llm_with_tools = llm.bind_tools([create_reminder_tool])

checkpointer = InMemorySaver()

structured_llm = llm.with_structured_output(IntentResponse)
reminder_llm = llm.with_structured_output(ReminderDetails)

def call_model(state: AgentState):

    response = llm_with_tools.invoke(state["messages"])

    return {
        "messages": [response]
    }
    
# --------------------------------------------------
# Node 1: Understand User Request
# --------------------------------------------------


def understand_request(state: AgentState):

    conversation = ""

    for message in state["conversation_history"]:
        conversation += f"{message['role']}: {message['content']}\n"

    prompt = f"""
    You are an intent classification assistant.

    Use the conversation history to understand the user's latest message.

    Conversation history:
    {conversation}

    Current user message:
    {state["user_message"]}

    Identify the user's intent.

    Available intents:
    - schedule_meeting
    - create_reminder
    - search_documents
    - general_query
    - clarification_required
    """

    response = structured_llm.invoke(prompt)

    return {
        "intent": response.intent,
        "conversation_history": [{"role": "user", "content": state["user_message"]}],
    }


def generate_final_response(state: AgentState):
    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


# --------------------------------------------------
# Node 2: Handle Meeting Requests
# --------------------------------------------------


def schedule_meeting(state: AgentState):
    return {"response": "Meeting scheduling workflow will start."}


# --------------------------------------------------
# Node 3: Handle Reminder Requests
# --------------------------------------------------


def create_reminder_node(state: AgentState):

    message = "What would you like me to remind you about?"

    return {
        "response": message,
        "pending_action": "create_reminder",
        "reminder_details": None,
        "conversation_history": [{"role": "assistant", "content": message}],
    }


# --------------------------------------------------
# Node 4: Handle Document Requests
# --------------------------------------------------


def search_documents(state: AgentState):
    return {"response": "Document search workflow will start."}


# --------------------------------------------------
# Handle Clarification
# --------------------------------------------------


def clarification_required(state: AgentState):

    message = (
        "Sure! What would you like me to help you with? "
        "I can schedule a meeting, create a reminder, "
        "or search for a document."
    )

    return {
        "response": message,
        "conversation_history": [{"role": "assistant", "content": message}],
    }


# --------------------------------------------------
# Node 5: Handle General Questions
# --------------------------------------------------


def general_response(state: AgentState):
    return {"response": "I can help you with general questions."}


# --------------------------------------------------
# Routing Function
# --------------------------------------------------


def route_request(state: AgentState):
    return state["intent"]


# --------------------------------------------------
# Handle Multi-turn Reminder Conversation
# --------------------------------------------------


def handle_pending_reminder(state: AgentState):

    current_datetime = datetime.now().astimezone().isoformat()

    existing_details = state.get("reminder_details") or {}

    prompt = f"""
    You are a reminder information extraction assistant.

    Extract these fields:
    - task
    - date
    - time

    Current date and time:
    {current_datetime}

    Previously collected reminder details:
    {existing_details}

    Latest user message:
    {state["user_message"]}

    Instructions:
    - Use both previously collected details and the latest message.
    - Preserve previously collected values unless the user changes them.
    - Convert relative dates into YYYY-MM-DD.
    - Convert time into 24-hour HH:MM format.
    - Return null for information that is still missing.
    - Never invent information.

    IMPORTANT:
    If the user explicitly provides a time that looks like a time
    but is invalid, preserve the original value instead of returning null.

    For example:
    - "25:00" should return "25:00"
    - "10:75" should return "10:75"

    Do not silently discard invalid values.
    Let the Pydantic validator validate them.
    """

    try:
        reminder = reminder_llm.invoke(prompt)
        reminder_details = reminder.model_dump()

    except ValidationError as error:
        errors = error.errors()

        invalid_fields = {item["loc"][0] for item in errors if item["loc"]}

        has_model_error = any(not item["loc"] for item in errors)

        if has_model_error:
            message = (
                "That date and time have already passed. "
                "Please provide a future date and time."
            )

        elif "date" in invalid_fields and "time" in invalid_fields:
            message = (
                "The date and time are invalid. "
                "Please provide a valid future date and time."
            )

        elif "date" in invalid_fields:
            message = (
                "That date is invalid or in the past. "
                "Please provide a valid date today or later."
            )

        elif "time" in invalid_fields:
            message = (
                "That time is invalid. Please provide a valid time in HH:MM format."
            )

        else:
            message = "Some reminder details are invalid. Please try again."

        return {
            "response": message,
            "reminder_details": existing_details,
            "pending_action": "create_reminder",
            "conversation_history": [
                {"role": "user", "content": state["user_message"]},
                {"role": "assistant", "content": message},
            ],
        }

    # Identify missing information
    missing_fields = [
        field for field in ["task", "date", "time"] if not reminder_details.get(field)
    ]

    if missing_fields:
        if "task" in missing_fields:
            message = "What would you like me to be reminded about?"

        elif "date" in missing_fields and "time" in missing_fields:
            message = "What date and time should I set for this reminder?"

        elif "date" in missing_fields:
            message = "What date should I set for this reminder?"

        else:
            message = "What time should I set for this reminder?"

        pending_action = "create_reminder"

    else:
        message = "All reminder details collected successfully."
        pending_action = "save_reminder"

    return {
        "response": message,
        "reminder_details": reminder_details,
        "pending_action": pending_action,
        "conversation_history": [
            {"role": "user", "content": state["user_message"]},
            {"role": "assistant", "content": message},
        ],
    }


def save_reminder_node(state: AgentState):

    reminder_details = state["reminder_details"]

    result = create_reminder_tool.invoke(
        {
            "task": reminder_details["task"],
            "reminder_date": reminder_details["date"],
            "reminder_time": reminder_details["time"],
        }
    )

    return {
        "response": result,
        "pending_action": None,
        "conversation_history": [{"role": "assistant", "content": result}],
    }


# --------------------------------------------------
# Route Based on Pending Action
# --------------------------------------------------


def route_by_pending_action(state: AgentState):

    if state["pending_action"] == "create_reminder":
        return "handle_pending_reminder"

    if state["pending_action"] == "save_reminder":
        return "save_reminder_node"

    return "understand_request"


def route_after_reminder_details(state: AgentState):

    if state["pending_action"] == "save_reminder":
        return "save_reminder_node"

    return "end"


# --------------------------------------------------
# Build LangGraph
# --------------------------------------------------

builder = StateGraph(AgentState)

builder.add_node("understand_request", understand_request)
builder.add_node("schedule_meeting", schedule_meeting)
builder.add_node("create_reminder", create_reminder_node)
builder.add_node("search_documents", search_documents)
builder.add_node("clarification_required", clarification_required)
builder.add_node("general_response", general_response)
builder.add_node("handle_pending_reminder", handle_pending_reminder)
builder.add_node("save_reminder_node", save_reminder_node)


builder.add_conditional_edges(
    START,
    route_by_pending_action,
    {
        "understand_request": "understand_request",
        "handle_pending_reminder": "handle_pending_reminder",
    },
)


builder.add_conditional_edges(
    "understand_request",
    route_request,
    {
        "schedule_meeting": "schedule_meeting",
        "create_reminder": "create_reminder",
        "search_documents": "search_documents",
        "clarification_required": "clarification_required",
        "general_query": "general_response",
    },
)

builder.add_conditional_edges(
    "handle_pending_reminder",
    route_after_reminder_details,
    {
        "save_reminder_node": "save_reminder_node",
        "end": END,
    },
)

builder.add_edge("schedule_meeting", END)
builder.add_edge("create_reminder", END)
builder.add_edge("search_documents", END)
builder.add_edge("clarification_required", END)
builder.add_edge("general_response", END)
builder.add_edge("save_reminder_node", END)


graph = builder.compile(checkpointer=checkpointer)


# --------------------------------------------------
# Main Function
# --------------------------------------------------


# def main():

#     # Conversation configurations
#     config = {"configurable": {"thread_id": "conversation_101"}}

#     config2 = {"configurable": {"thread_id": "conversation_202"}}

#     # First message
#     result1 = graph.invoke(
#         {
#             "user_message": "I want to create a reminder.",
#             "conversation_history": [],
#             "pending_action": None,
#             "reminder_details": None,
#         },
#         config=config,
#     )

#     print("First result:", result1)

#     # Second message
#     result2 = graph.invoke(
#         {"user_message": "Submit my project."},
#         config=config,
#     )

#     print("Second result:", result2)

#     # Third message
#     result3 = graph.invoke(
#         {"user_message": "Tomorrow at 25:00"},
#         config=config,
#     )

#     print("Third result:", result3)

#     # Fourth message
#     result4 = graph.invoke(
#         {"user_message": "I want to create another reminder."},
#         config=config,
#     )

#     print("Fourth result:", result4)

#     # Fifth message
#     result5 = graph.invoke(
#         {"user_message": "Attend the team meeting on Monday at 3 PM."},
#         config=config,
#     )

#     print("Fifth result:", result5)

#     # Separate conversation
#     result6 = graph.invoke(
#         {
#             "user_message": "Hello, I want to create a reminder.",
#             "conversation_history": [],
#             "pending_action": None,
#             "reminder_details": None,
#         },
#         config=config2,
#     )

#     print("Separate conversation:", result6)

#     print("Conversation 202:", graph.get_state(config2).values)

#     saved_state = graph.get_state(config)

#     print("Saved state:", saved_state.values)


# def main():

#     config = {"configurable": {"thread_id": "reminder_test_001"}}

#     result1 = graph.invoke(
#         {
#             "user_message": "I want to create a reminder.",
#             "conversation_history": [],
#             "pending_action": None,
#             "reminder_details": None,
#         },
#         config=config,
#     )

#     print("First response:", result1["response"])

#     result2 = graph.invoke(
#         {"user_message": "Complete AI Agent project"},
#         config=config,
#     )

#     print("Second response:", result2["response"])

#     result3 = graph.invoke(
#         {"user_message": "December 12, 2026 at 6 PM"},
#         config=config,
#     )

#     print("Third response:", result3["response"])


# def main():
#     response = llm_with_tools.invoke(
#         "Create a reminder to complete my AI Agent project "
#         "on December 12, 2026 at 6 PM."
#     )

#     print("LLM response:", response)
#     print("Tool calls:", response.tool_calls)



def main():
    # Step 1: Ask the LLM to select a tool
    model_result = call_model({
        "messages": [
            {
                "role": "user",
                "content": (
                    "Create a reminder to test ToolNode execution "
                    "on December 13, 2026 at 7 PM."
                )
            }
        ]
    })

    # Step 2: Execute the selected tool
    tool_result = tool_node.invoke(
        model_result,
        runtime=Runtime()
    )

    print("Tool execution result:", tool_result)

    # Step 3: Send tool result back to the LLM
    messages = model_result["messages"] + tool_result["messages"]

    # Step 4: Generate final response
    final_result = generate_final_response({
        "messages": messages
    })

    print("Final response:", final_result["messages"][-1].content)


if __name__ == "__main__":
    main()

