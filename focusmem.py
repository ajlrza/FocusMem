import time, math, orjson, os

from typing import Literal, Any

from oai_template import ChatCompletion

from dataclasses import dataclass

import datetime

@dataclass(slots=True)
class Coordinates:
    x: float
    y: float

@dataclass(slots=True)
class AtomicData:
    attention: str
    score: float

@dataclass(slots=True)
class ClusterData:
    attention: list[str]
    score: list[float]

@dataclass(slots=True)
class MemData():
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
        ...      score=20.0,
        ...    )
    """

    context_importance: float 
    context_relevance: float  
    atomic_data: AtomicData | None
    cluster_data: ClusterData | None

    def store(self, attention: str | list[str], score: float | list[float]) -> None:


        if ((not isinstance(attention, str) and not isinstance(score, float))
            and (not isinstance(attention, list) and not isinstance(score, list))
        ):
            raise TypeError(f"attention and score are neither a str, float, or lists, {attention}, {score}")

        valid_attn = isinstance(attention, str) or (
            isinstance(attention, list) and all(isinstance(x, str) for x in attention)
        )

        valid_score = isinstance(score, float) or (
            isinstance(score, list) and all(isinstance(x, float) for x in score)
        )

        if  not (valid_attn and valid_score):
            raise TypeError(f"attention and score are neither a str, float or list of string or float, {attention}, {score}")

        if ((not isinstance(attention, str) or not isinstance(score, float))
            and ((not isinstance(attention, list) or not isinstance(score, list)))
        ):
            raise TypeError(f"attention and score must both be single values or both be equal lists, {attention}, {score}")

        if (
            isinstance(attention, list)
            and valid_attn
            and isinstance(score, list)
            and valid_score
            and len(attention) != len(score)
        ):
            raise ValueError(f"attention and score lists must be equal in length, {attention}, {score}")

        if isinstance(attention, str) and isinstance(score, float):
            self.atomic_data = AtomicData(attention=attention, score=score)
        elif isinstance(attention, list) and isinstance(score, list):
            self.cluster_data = ClusterData(attention=attention, score=score)
        else:
            raise TypeError

        return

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
...             score=20.0,
...         ),
...     ],
... },
... {
...     "1.5,2.3": [
...         Mem(
...             context_importance=1.5,
...             context_relevance=2.3,
...             focused_attention="Test",
...             score=20.0,
...         ),
...         Mem(
...             context_importance=1.5,
...             context_relevance=2.3,
...             focused_attention="Test Again",
...             score=20.0,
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
                "score": {
                    "type": "number",
                    "description":  "decayable attention score based on context importance and context relevance. Must be a plain decimal between 0.00 and 1.00 (e.g., 0.55). Do not use scientific notation, NaN, or text."
                },
            },
            "required": ["output", "attention", "x", "y", "score"],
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

        if time_delta_seconds <= 0:
            print("Elapsed time does not warrant exponential decay yet.")
            return current_attention_score

        elif time_delta_seconds > 0:
            decay_factor = math.exp(-decay_rate * time_delta_seconds)

        decayed_current_attention = current_attention_score * decay_factor
        
        return decayed_current_attention

def decay(
    current_mem: dict[str, MemData], 
    anchor: dict[str, MemData], 
    xy: Coordinates, 
    time: float, 
    rate: float,
    ) -> tuple[dict[str, MemData]] | None:

    anchor_key = list(anchor)[0]

    anchor_val = anchor[anchor_key]

    curr_val: MemData = current_mem[f"{xy.x},{xy.y}"]

    # If anchor exists, check current score and decay
    if anchor and len(current_mem) > 1:

        if anchor_key not in current_mem:
            
            del anchor[anchor_key]
            anchor[f"{xy.x},{xy.y}"] = curr_val

            return (current_mem, anchor)

        # Assume both the anchor mem and current_mem's memdata have atomic attention and score by wrapping around try-except
        try:

            decay_anchor: bool = curr_val.atomic_data.score > anchor_val.atomic_data.score
            new_anchor_score = decay_compute(anchor[anchor_key].atomic_data.score, time, rate) if decay_anchor else anchor[anchor_key].atomic_data.score

            if new_anchor_score > 0:

                current_mem[anchor_key].atomic_data.score = new_anchor_score
                anchor[anchor_key].atomic_data.score = new_anchor_score

            elif new_anchor_score <= 0:

                current_mem.pop(anchor_key)
                del anchor[anchor_key]

                anchor[f"{xy.x},{xy.y}"] = curr_val
                
            return (current_mem, anchor)
            
        except AttributeError:

            # Generalize the attribute accessing, the try-block failed which means one of them is a different attribute.
            curr_val_data = curr_val.atomic_data if curr_val.atomic_data else curr_val.cluster_data
            anchor_val_data = anchor_val.atomic_data if anchor_val.atomic_data else anchor_val.cluster_data    
            
            if isinstance(curr_val_data, ClusterData) and isinstance(anchor_val_data, AtomicData):

                mean_curr_score = sum(score for score in curr_val_data.score) / len(curr_val_data.score)
                new_anchor_score = decay_compute(anchor_val_data.score, time, rate) if mean_curr_score > anchor_val_data.score else anchor_val_data.score

                if new_anchor_score == anchor_val_data.score:
                    return (current_mem, anchor)

                if new_anchor_score > 0:

                    current_mem[anchor_key].atomic_data.score = new_anchor_score
                    anchor[anchor_key].atomic_data.score = new_anchor_score

                elif new_anchor_score <= 0:

                    current_mem.pop(anchor_key)
                    del anchor[anchor_key]

                    anchor[f"{xy.x},{xy.y}"].atomic_data.score = curr_val_data
                    
            elif isinstance(anchor_val_data, ClusterData) and isinstance(curr_val_data, AtomicData):

                # Aggregate via mean scoring, so it represents the list of scores as a greater whole
                # Rather than checking per anchor cluster data score against current mem data

                mean_anchor_score = sum(score for score in anchor_val_data.score) / len(anchor_val_data.score)
                new_anchor_score = None

                if mean_anchor_score > curr_val_data.score:
                    new_anchor_score = decay_compute(mean_anchor_score, time, rate)

                if new_anchor_score is None:
                    return (current_mem, anchor)

                if new_anchor_score > 0:

                    for i in range(len(anchor_val_data.score)):

                        # Update each score to the decayed mean score, which means each list of attention
                        # are the same in terms of score, from the decayed mean since we do not do single decays

                        # Synchronized score update
                        anchor[anchor_key].cluster_data.score[i] = decay_compute(anchor_val_data.score[i], time, rate)

                        current_mem[anchor_key].cluster_data.score[i] = decay_compute(anchor_val_data.score[i], time, rate)

                elif new_anchor_score <= 0:
                    
                    current_mem.pop(anchor_key)
                    del anchor[anchor_key]

                    anchor[f"{xy.x},{xy.y}"].atomic_data= curr_val_data
                
            # If both anchor mem and current_mem are lists, branch by their list of Mem count
            elif isinstance(anchor_val_data, ClusterData) and isinstance(curr_val_data, ClusterData):

                # Aggregate via mean scoring, so it represents the list of scores as a greater whole
                # Rather than checking per anchor cluster data score against current mem data

                mean_anchor_score = sum(score for score in anchor_val_data.score) / len(anchor_val_data.score)
                mean_curr_score = sum(score for score in curr_val_data.score) / len(curr_val_data.score)

                new_anchor_score = None

                if mean_curr_score > mean_anchor_score:
                    new_anchor_score = decay_compute(mean_anchor_score, time, rate)

                if new_anchor_score is None:
                    return (current_mem, anchor)

                if new_anchor_score > 0:

                    for i in range(len(anchor_val_data.score)):

                        # Update each score to the decayed mean score, which means each list of attention
                        # are the same in terms of score, from the decayed mean since we do not do single decays

                        # Synchronized score update
                        anchor[anchor_key].cluster_data.score[i] = decay_compute(anchor_val_data.score[i], time, rate)

                        current_mem[anchor_key].cluster_data.score[i] = decay_compute(anchor_val_data.score[i], time, rate)
                    
                elif new_anchor_score <= 0:

                    current_mem.pop(anchor_key)
                    del anchor[anchor_key]

                    anchor[f"{xy.x},{xy.y}"].cluster_data = curr_val_data                                   

            return (current_mem, anchor)

    else:
        return (current_mem, anchor)
# -----------------------------------------------------------------------------------------------------------------------------

class Focus:

    current_mem: dict[str, MemData]
    current_mem_keys: list
    anchor: dict[str, MemData]
    attention_count: int
    time: float
    decay_rate: float
    capacity: int

    __slots__ = ['current_mem', 'current_mem_keys', 'anchor', 'attention_count', 'time', 'decay_rate', 'capacity']
     
    def __init__(self, decay_rate: float, capacity: int):
        
        self.current_mem = {}
        self.current_mem_keys = list(self.current_mem)
        self.anchor = {}
        self.attention_count = 0
        self.time = time.time()
        self.decay_rate = decay_rate
        self.capacity = capacity

    def attach(self, deep_memory: bool = False) -> None | str:

        if len(self.current_mem) > self.capacity:

            self.current_mem.pop(self.current_mem_keys[0])
            self.current_mem_keys.pop()

        if not self.current_mem:
            # If none, gate object should skip adding it to the API schema.
            return None

        if deep_memory:
            return orjson.dumps(self.current_mem)

        # Return the first row in the 2D array via dictionary,
        # first row is the attention anchor for the current session

        serialized_anchor = orjson.dumps(self.anchor)
        return serialized_anchor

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

        if len(new_attention) != 5:
            print("Incomplete keys.", new_attention)
            return False

        schema_keys = ["output", "attention", "x", "y", "score"]

        for key in new_attention:
            
            if key == "attention" and new_attention[key] == False:
                return

            elif key not in schema_keys:
                print(f"{key} does not exist in the intended schema.")
                return False

        if (
            not isinstance(new_attention["x"], float)
            or
            not isinstance(new_attention["y"], float)
            or
            not isinstance(new_attention["score"], float)
        ):
            is_x_not_float: bool = not isinstance(new_attention["x"], float)
            is_y_not_float: bool = not isinstance(new_attention["y"], float)
            is_score_not_float: bool = not isinstance(new_attention["score"], float)

            could_be_x: Any | float = new_attention["x"] if is_x_not_float else False
            could_be_y: Any | float = new_attention["y"] if is_y_not_float else False
            could_be_score: Any | float = new_attention["score"] if is_score_not_float else False

            print(f"{could_be_x or could_be_y or could_be_score} is not a float number.")

            return False

        x: Any = new_attention["x"]
        y: Any = new_attention["y"]
        score: Any = new_attention["score"]

        try:

            convert_x = float(x)
            convert_y = float(y)
            convert_score = float(score)

            is_x_nan: bool = math.isnan(convert_x)
            is_y_nan: bool = math.isnan(convert_y)
            is_score_nan: bool = math.isnan(convert_score)

            is_x_inf: bool = math.isinf(convert_x)
            is_y_inf: bool = math.isinf(convert_y)
            is_score_inf: bool = math.isinf(convert_score)

            x_bad = is_x_nan or is_x_inf
            y_bad = is_y_nan or is_y_inf
            score_bad = is_score_nan or is_score_inf       

            # Truth table filter

            bad_val = None

            match (bool(x_bad), bool(y_bad), bool(score_bad)):
                case (False, True, False):
                    bad_val = y
                case (True, False, False):
                    bad_val = x
                case (False, False, True):
                    bad_val = score
                case (True, True, True):
                    bad_val = (x, y, score)
                case _:
                    bad_val = None

            if bad_val:
                print(f"Invalid coordinate: {bad_val}")
                return False

        except Exception as e:
            print(f"Invalid coordinate: {e}")
            return False

        if (("e" in str(x) or "E" in str(x))) or (("e" in str(y) or "E" in str(y))) or (("e" in str(score) or "E" in str(score))):

            x_has_it = x if ("e" in str(x) or "E" in str(x)) else False
            y_has_it = y if ("e" in str(y) or "E" in str(y)) else False
            score_has_it = score if ("e" in str(score) or "E" in str(score)) else False

            print(f"Exponential floating point value: {x_has_it or y_has_it or score_has_it}")
            return False

        xy: Coordinates = Coordinates(x=float(x), y=float(y))
        
        self.push_attention(new_attention["output"], xy, score)
        return

    def push_attention(self, attention: str, xy: Coordinates, score: float) -> None | Literal[False]:

        '''
            Pushing to the attention space is what makes the LLM agent remember what to remember on,
            and rely on for context during agent session.
        '''

        if not isinstance(xy, Coordinates):
            print(f"{xy} is not a Coordinate object.")
            return False

        will_decay: bool = False 

        # Per attention push to memory, check if memory is not empty, which means there is an anchor.
        # Check dict instead of int for less bytes from int object
        if self.current_mem:
            will_decay = True

        # Fresh memory, not yet decayable so return early.
        if f"{xy.x},{xy.y}" not in self.current_mem:

            self.current_mem[f"{xy.x},{xy.y}"] = MemData(
                context_importance=xy.x,
                context_relevance=xy.y,
                data=AtomicData(
                    focused_attention=attention,
                    score=score
                )
            )
            self.attention_count += 1

        # An instance if the llm judges it the same as the other,
        # we will group them instead
        elif f"{xy.x},{xy.y}" in self.current_mem:

            held_atomic_data: AtomicData | None = self.current_mem[f"{xy.x},{xy.y}"].atomic_data 
            held_cluster_data: ClusterData | None = self.current_mem[f"{xy.x},{xy.y}"].cluster_data

            if held_cluster_data:

                held_cluster_data.attention.append(attention)
                held_cluster_data.score.append(score)

                self.current_mem[f"{xy.x},{xy.y}"].atomic_data = held_atomic_data

            elif held_atomic_data:  

                init_score_cluster: list[float] = []
                init_attn_cluster: list[str] = []

                init_attn_cluster.append(held_atomic_data.attention)
                init_score_cluster.append(held_atomic_data.score)

                init_attn_cluster.append(attention)
                init_score_cluster.append(score)

                held_cluster_data = ClusterData(
                    attention=init_attn_cluster,
                    score=init_score_cluster
                )

                self.current_mem[f"{xy.x},{xy.y}"].atomic_data = held_atomic_data

            self.attention_count += 1
            return

        if f"{xy.x},{xy.y}" not in self.current_mem_keys:    
            self.current_mem_keys.append(f"{xy.x},{xy.y}")

        # If there is no anchor yet and already contains stored memory
        elif not self.anchor and self.current_mem_keys:
            self.anchor[self.current_mem_keys[0]] = self.current_mem[self.current_mem_keys[0]]

        elif will_decay and self.anchor:
            # Decay returns the updated current mem and anchor, if anchor key doesn't actually exist, anchor is the latest attention
            self.current_mem, self.anchor = decay(self.current_mem, self.current_mem_keys, self.anchor, xy, self.time, self.decay_rate)
        else:
            return
        return

    def push_history(self, json_file_path: str, fallback_txt_file_path: str) -> None:

        date_key = str(datetime.date.today())

        if os.path.exists(json_file_path):

            history_json_file: dict[str, Any] = {}

            try:

                with open(json_file_path, 'r', encoding="utf-8") as json_read:

                    history_json_file = orjson.loads(json_read.read())

            except Exception as e:
                print(e)

            if date_key in history_json_file:

                orig_holder: list[dict[str, Any]] | dict[str, Any] = history_json_file[date_key]

                if isinstance(history_json_file[date_key], list):
                    orig_holder.append(self.current_mem)

                elif isinstance(orig_holder, dict):
                    
                    merged: list[dict[str, Any]] = []
                    merged.append(orig_holder)
                    
                    merged.append(self.current_mem)
                    orig_holder = merged

                history_json_file[date_key] =  orig_holder

            elif date_key not in history_json_file:

                history_json_file[date_key] = self.current_mem

            try:
                with open(json_file_path, 'wb') as json_write:

                    converted_curr_mem = orjson.dumps(obj=history_json_file, option=orjson.OPT_INDENT_2)

                    json_write.write(converted_curr_mem)
                    json_write.close()

            except Exception as e:

                print(e)

                with open(fallback_txt_file_path, 'a', encoding="utf-8") as txt_file_write:

                    if history_json_file:
                        txt_file_write.write(f"{str(history_json_file)}\n")

                    elif not history_json_file:
                        txt_file_write.write(f"{str(self.current_mem)}\n")
                        
                    txt_file_write.close()
        else:
            with open(json_file_path, 'wb') as json_file_create_file:

                json_mem = orjson.dumps(obj=self.current_mem, option=orjson.OPT_INDENT_2)

                json_file_create_file.write(json_mem)
                json_file_create_file.close()
        return