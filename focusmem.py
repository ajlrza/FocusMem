import time, math, orjson
import numpy as np
from typing import Literal, Any
from oai_template import ChatCompletion
from dataclasses import dataclass

@dataclass(slots=True)
class Coordinates:
    x: int
    y: int

@dataclass(slots=True)
class Mem():
    """
    Core data structure of FocusMem.

    Attributes:
        context_importance: x point, dictates how important the focused attention is
        context_relevance: y point, dictates how relevant the focused attention is
        focused_attention: The string message as attention
        score: Relevance score computation

    Examples:

        >>> Mem(
        ...      context_importance=1.5,
        ...      context_relevance=2.3,
        ...      focused_attention="Test",
        ...      score=100.0,
        ...    )
    """

    context_importance: float | list[float]
    context_relevance: float | list[float] 
    focused_attention: str
    score: float

"""
The gate anchor that uses FocusMem's core mem dataclass.
It is the internal focused memory of the agent

Attributes:
current_memory_space: A dictionary-based structure for coordinate mapping of mem data.

Examples:

>>> {
...     "1.5,2.3": [
...         Mem(
...             context_importance=1.5,
...             context_relevance=2.3,
...             focused_attention="Test",
...             score=100.0,
...         ),
...     ],
... },
... {
...     "1.5,2.3": [
...         Mem(
...             context_importance=1.5,
...             context_relevance=2.3,
...             focused_attention="Test",
...             score=100.0,
...         ),
...         Mem(
...             context_importance=1.5,
...             context_relevance=2.3,
...             focused_attention="Test Again",
...             score=100.0,
...         ),
...     ],
... },

"""

### Mem & CurrentMem are synonymous in documentation for better understanding, refer to them at the same time.

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "attention_update",
        "description": "Attention to the user's message, its context relevance and importance and based on previous attention.",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "output": {
                    "type": "string",
                    "description": "Response to user."
                },
                "attention": {
                    "type": "boolean",
                    "description": "True or False only. Do not capitalize as True/False if outputting raw JSON. Focus on this output or not = context"
                }, 
                "x": {
                    "type": "number",
                    "description": "context importance coordinate. Must be a plain decimal number between 0.00 and 1.00 (e.g., 0.55). Do not use scientific notation, NaN, or text. X coordinate -> Memory Space"
                },
                "y": {
                    "type": "number",
                    "description":  "context relevance coordinate. Must be a plain decimal number between 0.00 and 1.00 (e.g., 0.55). Do not use scientific notation, NaN, or text. Y coordinate -> Memory Space"
                },
            },
            "required": ["output", "attention", "x", "y"],
            "additionalProperties": False,
        }
    }
}

# -----------------------------------------------------------------------------------------------------------------------------


def decay_compute(current_attention_score: float, last_timestamp: float, decay_rate: float) -> float:
        """
        Applies exponential decay to the working memory based on elapsed time.
        """
        current_time = time.time()
        time_delta_seconds = current_time - last_timestamp
        decay_factor = 0

        if (time_delta_seconds <= 0):
            print("Elapsed time does not warrant exponential decay yet.")
            return current_attention_score
        elif (time_delta_seconds > 0):
            decay_factor = np.exp(-decay_rate * time_delta_seconds)

        decayed_current_attention = current_attention_score * decay_factor
        
        return decayed_current_attention

def decay(current_mem: dict[str, Mem | list[Mem]], anchor: tuple[str, Mem | list[Mem]], xy: Coordinates, time, rate) -> dict[str, Mem | list[Mem]]:

    current_attention: Mem | list[Mem] = current_mem[f"{xy.x},{xy.y}"]

    # If anchor exists, check current score and decay
    if (anchor and len(current_mem) > 1):

        # Assume both the anchor mem and current_mem are not list by wrapping around try-except
        try:

            decay_anchor: bool = current_attention.score > anchor[1].score
            attention = decay_compute(anchor[1].score, time, rate) if decay_anchor else anchor[1].score

            if (attention <= 0):
                current_mem.pop(anchor[0])
                return
                
            current_mem[anchor[0]].score = attention
            return current_mem
            
        except AttributeError:
            # The list of mems will be decayed the same, as they're under the same context importance and relevance.
            # Such that, their value lies within compounding the focused attention, rather than variability of scores.

            decay = 0.0
            
            if (isinstance(current_attention, list) and isinstance(anchor[1], Mem)):
                
                sample_curr = current_attention[0].score
                mean_curr_score = 0

                mean_curr_score = sum(mem.score for mem in current_attention) / len(current_attention)
                new_anchor_score = decay_compute(anchor[1].score, time, rate) if mean_curr_score > anchor[1].score else anchor[1].score

                if (new_anchor_score <= 0):
                    current_mem.pop(anchor[0])
                    return current_mem
                    
                elif (new_anchor_score == sample_curr):
                    return current_mem

                current_mem[anchor[0]].score = new_anchor_score

            elif (isinstance(anchor[1], list) and isinstance(current_attention, Mem)):

                sample_anchor = anchor[1][0].score
                mean_curr_score = 0

                mean_curr_score = sum(mem.score for mem in anchor[1]) / len(anchor[1])
                new_anchor_score = decay_compute(sample_anchor, time, rate) if mean_curr_score > current_attention.score else sample_anchor

                if (new_anchor_score <= 0):
                    current_mem.pop(anchor[0])
                    return current_mem

                elif (new_anchor_score == sample_anchor):
                    return current_mem

                for anchor_mem in anchor[1]:

                    anchor_mem.score = new_anchor_score

                current_mem[anchor[0]] = anchor[1]
                
            # If both anchor mem and current_mem are lists, branch by their list of Mem count
            elif (isinstance(current_attention, list) and isinstance(anchor[1], list)):

                sample_curr = current_attention[0].score
                sample_anchor = anchor[1][0].score

                new_anchor_score = decay_compute(sample_anchor, time, rate) if sample_curr > sample_anchor else sample_anchor

                if (new_anchor_score <= 0):
                    current_mem.pop(anchor[0])
                    return current_mem
                elif (new_anchor_score == sample_anchor):
                    return current_mem

                for anchor_mem in anchor[1]:

                    anchor_mem.score = new_anchor_score

                current_mem[anchor[0]] = anchor[1]

            return current_mem

    else:
        return current_mem
# -----------------------------------------------------------------------------------------------------------------------------

class Focus:

    current_mem: dict[str, Mem | list[Mem]]
    attention_count: int
    time: float
    decay_rate: float
    capacity: int

    __slots__ = ['current_mem', 'attention_count', 'time', 'decay_rate', 'capacity']
     
    def __init__(self, decay_rate: float, capacity: int):
        
        self.current_mem = {}
        self.attention_count = 0
        self.time = time.time()
        self.decay_rate = decay_rate
        self.capactiy = capacity

    def attach(self, deep_memory: bool = False) -> None | dict[str, Mem | list[Mem]] | tuple[str, Mem | list[Mem]]:

        current_mems = list(self.current_mem.keys())

        if (self.current_mem > self.capacity):
            self.current_mem.pop([current_mems[-1]])

        if (not self.current_mem):
            # If none, gate object should skip adding it to the API schema.
            return None

        if (deep_memory):
            return self.current_mem

        # Return the first row in the 2D array via dictionary,
        # first row is the attention anchor for the current session

        return self.current_mem[current_mems[0]]

    def process(self, agent_response: ChatCompletion) -> None | Literal[False]:
        '''
            The LLM has a system prompt that must determine on its own whether
            to focus on its current response, by outputting a schematic response
        '''
        try:
            new_attention = orjson.loads(agent_response.choices[0].message.content)
        except Exception as e:
            print(e)
            return False

        if not isinstance(new_attention, dict):
            print(f"{new_attention} is not a dictionary object.")
            return False

        if (len(new_attention) != 4):
            print("Incomplete keys.", new_attention)
            return False

        schema_keys = ["output", "attention", "x", "y"]

        for key in new_attention.keys():
            
            if (key == "attention" and new_attention[key] == False):
                return

            elif (key not in schema_keys):
                print(f"{key} does not exist in the intended schema.")
                return False

        if (
            not isinstance(new_attention["x"], float)
            or
            not isinstance(new_attention["y"], float)
        ):
            is_x_not_float: bool = not isinstance(new_attention["x"], float)
            is_y_not_float: bool = not isinstance(new_attention["y"], float)

            could_be_x: any | float = new_attention["x"] if is_x_not_float else False
            could_be_y: any | float = new_attention["y"] if is_y_not_float else False

            print(f"{could_be_x or could_be_y} is not a float number.")

            return False

        x: Any = new_attention["x"]
        y: Any = new_attention["y"]

        try:
            float(x)
            float(y)

            is_x_nan: bool = math.isnan(float(x))
            is_y_nan: bool = math.isnan(float(y))

            is_x_inf: bool = math.isinf(float(x))
            is_y_inf: bool = math.isinf(float(y))

            x_bad = is_x_nan or is_x_inf
            y_bad = is_y_nan or is_y_inf

            # Truth table
            bad_val = y if not x_bad and y_bad else (x if not y_bad and x_bad else ((x,y) if x_bad and y_bad else None))

            if (bad_val):
                print(f"Invalid coordinate: {bad_val}")
                return False

        except Exception as e:
            print(f"Invalid coordinate: {e}")
            return False

        if (("e" in str(x) or "E" in str(x)) or ("e" in str(y) or "E" in str(y))):

            x_has_it = x if ("e" in str(x) or "E" in str(x)) else False
            y_has_it = y if ("e" in str(y) or "E" in str(y)) else False

            print(f"Exponential floating point value: {x_has_it or y_has_it}")
            return False

        xy: Coordinates = Coordinates(x=float(x), y=float(y))
        
        self.push_attention(new_attention["output"], xy)
        return

    def push_attention(self, attention: str, xy: Coordinates) -> None | Literal[False]:

        '''
            Pushing to the attention space is what makes the LLM agent remember what to remember on,
            and rely on for context during roleplays.
        '''

        if not isinstance(xy, Coordinates):
            print(f"{xy} is not a Coordinate object.")
            return False

        # Per attention push to memory, check the current attention anchor and it's score to decay.
        anchor: tuple[str, Mem | list[Mem]]

        if (not self.current_mem):
            anchor = None

        # Fresh memory, not yet decayable so return early.
        if (f"{xy.x},{xy.y}" not in self.current_mem):

            self.current_mem[f"{xy.x},{xy.y}"] = Mem(
                context_importance=xy.x,
                context_relevance=xy.y,
                focused_attention=attention,
                score=100.0
            )
            self.attention_count += 1

        # An instance if the llm judges it the same as the other,
        # we will group them instead
        elif (f"{xy.x},{xy.y}" in self.current_mem):

            orig_holder = self.current_mem[f"{xy.x},{xy.y}"]

            new_mem = Mem(
                context_importance=xy.x,
                context_relevance=xy.y,
                focused_attention=attention,
                score=100.0
            )

            if (isinstance(orig_holder, list)):
                orig_holder.append(new_mem)

            elif (isinstance(orig_holder, Mem)):
                
                merged: list[Mem] = []
                merged.append(orig_holder)
                
                merged.append(new_mem)
                orig_holder = merged

            self.current_mem[f"{xy.x},{xy.y}"] = orig_holder

            self.attention_count += 1

        if (anchor):
            decayed_mem = decay(self.current_mem, anchor, xy, self.time, self.decay_rate)
            self.current_mem = decayed_mem
        else:
            return

        return