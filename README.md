<img src="./logo.png"/>

# FocusMem

A lightweight memory layer for agents. Your agent filters what’s worth keeping from each turn, and a bounded working memory decays old items and builds a focused context for the agent interaction, so prompts don’t grow with the conversation and establish realism with real-life conversation attention & working memory

# FocusMem: Dev Workflow Guide

FocusMem uses a two-way data structure system: a runtime python dict and json storage dict. The python dictionary serves as the interface for runtime, and hot-path operations, whereas the json dict serves as the history, storage, and for cold-path operations. 

You must use the ```.attach()``` method from ```Gate``` class to feed the current memory attention anchor to the LLM model of your chatbot.
The Gate itself houses the "focused memory" and feeds this onto the focused context of the agent.

## Prerequisites

Before using FocusMem, ensure your environment meets the following requirements at [requirements.txt](https://github.com/ajlrza/FocusMem/pyproject.toml)
If prerequisites are not yet installed or are outdated, follow the steps below

## Installation

You can install the `FocusMem` package directly from the Git repository using pip.

```bash
pip install git+https://github.com/ajlrza/FocusMem.git
```

```bash
pip install -r requirements.txt
```

# FocusMem's Conceptual Framework

FocusMem uses a concept called "attention anchor" as semantic signal to the agent,
which is the latest inserted item in the stored focus memory, following a First-in, First-out (FIFO) convention 
and decays over time. 

```focused_text``` is the text inputs from the agent interaction, which comes from you.
The agent itself stores your text inputs in the Mem class, and therefore
labelling it as attention.

<br>
1. stored Mem that reaches the threshold for decaying: less than the baseline mean of context
importance and context relevance and must not have a score of 1OO. 
<br>
2. stored Mem that does not reach the threshold for decaying: not less than the baseline mean of context
importance and context relevance and must not have a score of 1OO.

Reaching the decay threshold results in a doubled decay rate, which speeds up its eviction
and is considered conceptually as "forgotten"

As the stored memory grows, difference in baseline mean of context importance and context relevance would vary,
and therefore updating the baseline mean for each.


# Quirks

You can also set up the capacity of how much the memory should store, blocking only when it reaches the
capacity that is greater than or equal to it. The set interval also ensures that, your decay computation is 
controllable.

There is also a ```STANDARD_SCHEMA``` and ```FULL_SCHEMA``` that offers more composition for each stored focused_text, 
attention booleans, and scores. With ```STANDARD_SCHEMA```, the only constraint is that focused_text, attention, and
scores are all atomic data types. This is suitable for token preservation (if using cloud API) or memory preservation
(if offline inference). The ```FULL_SCHEMA``` is suitable to provide fuller context to the agent, with the token/memory tradeoffs
as earlier. 

You can also store the in-memory data to a JSON file by using push_attention() which automatically fallbacks
to a ```.txt``` file write in case the JSON fails to decode. In the fallback, it appends teh stored
in-memory data as a new line to the text file, acting as a back-up file.

# Example Conceptual Flow

```
m₁ ⟶ [m₁]ᶜ¹
m₂ ⟶ [m₂, m₁]ᶜ²  Δ(m₁)
m₃ ⟶ [m₃, m₂]ᶜ³  Δ(m₂)  ✕(m₁)
```
Legend:
<br>
``mᵢ`` — the i-th incoming memory 
<br>
``[mₙ, ..., m₁]``— Mem dataclass or memory
<br>
``ᶜⁿ`` — anchor applied on next prompt; via ``attach()`` is the head after event n
<br>
``Δ(mᵢ)`` — anchor applied on next prompt; via ``decay_compute() ``
<br>
``✕(mᵢ)`` — previous anchor evicted that decayed out
<br>

# FocusMem Example Usage

> Assuming an openAI chat template

```python

from FocusMem import focusmem

focus_memory = mem.Focus()

def roleplay(rp_msg):
    try:
        
        response = client.chat.completions.create(
            model="gpt-4o", 
            messages=[
                {
                    "role": "system",
                    "content": "ROLEPLAY SYSTEM PROMPT HERE"
                },
                {
                    "role": "system",
                    "content": focus_memory.attach()
                }
                {
                    "role": "user",
                    "content": rp_msg,
                },
            ],
            schema = focus_memory.STANDARD_SCHEMA
            temperature=0.7,
            max_tokens=150
        )
        
        message = response.choices[0].message.content
        attention = mem_gate.process(message)

        return message

    except Exception as e:
        print(f"An error occurred: {e}")
```

# Example Stored Working Memory - Python

```python

from dataclasses import dataclass, field
from typing import Optional

# Initial memory space
None

# First interaction with roleplay agent
{
    '1,2': MemData(
        context_importance=1,
        context_relevance=2,
        atomic_data=AtomicData(
            attention='User likes coffee',
            score=90.0
        ),
        cluster_data=None
    )
}

# Second interaction with agent
{
    '1,2': MemData(
        context_importance=1,
        context_relevance=2,
        atomic_data=None,
        cluster_data=ClusterData(
            focused_attention=['User likes coffee', 'Roleplay in a cafe'],
            score=[90.0, 75.0]
        )
    ),
    '3,4': MemData(
        context_importance=3,
        context_relevance=4,
        atomic_data=AtomicData(
            attention='Roleplay in a cafe',
            score=75.0
        ),
        cluster_data=None
    )
}

# N-times interaction with agent
{
    '1,2': MemData(
        context_importance=1,
        context_relevance=2,
        atomic_data=None,
        cluster_data=ClusterData(
            focused_attention=['User likes coffee', 'Roleplay in a cafe', '...', 'N-th focused attention'],
            score=[90.0, 75.0, ..., 40.0]
        )
    ),
    '3,4': MemData(
        context_importance=3,
        context_relevance=4,
        atomic_data=None,
        cluster_data=ClusterData(
            focused_attention=['Roleplay in a cafe', '...'],
            score=[75.0, ...]
        )
    ),
    'N,N': MemData(
        context_importance=N,
        context_relevance=N,
        atomic_data=AtomicData(
            attention='N-th focused attention',
            score=NN.N
        ),
        cluster_data=None
    )
}

```

# Example Stored Working Memory - JSON

```json
[
  {
    "context_importance": 1,
    "context_relevance": 2,
    "atomic_data": null,
    "cluster_data": {
      "focused_attention": ["User likes coffee", "Roleplay in a cafe"],
      "score": [90.0, 75.0]
    }
  },
  {
    "context_importance": 3,
    "context_relevance": 4,
    "atomic_data": {
      "attention": "N-th focused attention",
      "score": 40.0
    },
    "cluster_data": null
  }
```

> [!NOTE]
> **FocusMem Usage:** FocusMem offers the Focus class and can be used wherever, as long as ```.attach()``` is called and added within the agent's and are not coming from the user itself. Meaning, ```.attach()``` must be glued onto the LLM layer of your software or agent, rather than onto the user's since this could cause an intention mismatch for FocusMem use-case.

> [!NOTE]
> I had Claude to debug some runtime errors, which I overlooked but verified. None of the code was vibe-coded, however I did use some code snippets, applied them, and modified. Concepts and mechanisms were stress-tested by Claude & Mistral which helped me in debugging/implementing better
