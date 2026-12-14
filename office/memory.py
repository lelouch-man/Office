import json, os
PATH = "memory/state.json"

def load():
    if os.path.exists(PATH):
        return json.load(open(PATH))
    return {"trials": [], "lessons": []}

def save(state):
    os.makedirs("memory", exist_ok=True)
    json.dump(state, open(PATH, "w"), indent=2)
