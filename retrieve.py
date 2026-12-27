import json, urllib.request as u, urllib.error, time, sys, random
from tokenizers import Tokenizer
from pathlib import Path
from transformers.utils.chat_template_utils import _compile_jinja_template

T = Tokenizer.from_file("/model/tokenizer.json")
template = _compile_jinja_template(Path("/model/chat_template.jinja").read_text())
import os

base = os.getenv("URL", "http://127.0.0.1:8892")


def msg(s):
    return [dict(role="user", content=s)]


def length(s):
    return len(
        T.encode(
            template.render(
                messages=msg(s),
                add_generation_prompt=True,
                reasoning_effort="no_think",
                tools=None,
            ),
            add_special_tokens=False,
        ).ids
    )


def ask(s, n):
    start = time.monotonic()
    resp = json.load(
        u.urlopen(
            u.Request(
                base + "/v1/chat/completions",
                data=json.dumps(dict(messages=msg(s), max_tokens=n)).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=28800,
        )
    )
    txt = resp["choices"][0]["message"]["content"]
    print(resp["usage"], repr(txt), round(time.monotonic() - start, 2), flush=True)
    return txt, resp["usage"]["prompt_tokens"]


def document(goal):
    rng = random.Random(190)
    words = " red blue green gray oak pine ash elm bird wolf fish rock leaf cloud road field hill wind rain moon".split()
    s = "Read the entire document. Remember the three project passcodes. Ignore filler.\n"
    end = "\nWhat are the project passcodes for Maple, Cedar and Birch, in that order? Reply with only the three numbers."
    for name, value, count in [
        ("Maple", 816927, goal // 2),
        ("Cedar", 475203, goal // 2 - 500),
        ("Birch", 639158, 20),
    ]:
        filler = T.encode(
            " ".join(rng.choices(words, k=count)), add_special_tokens=False
        ).ids[:count]
        s += f"\nIMPORTANT: Project {name} passcode is {value}.\n" + T.decode(filler)
    size = length(s + end)
    if size > goal:
        s = s.rsplit(" ", size - goal + 16)[0]
        size = length(s + end)
    return s + " red" * (goal - size) + end


print(json.load(u.urlopen(base + "/v1/models")))
assert "Tokyo" in ask("What is the capital of Japan? One word.", 12)[0]
try:
    ask(" red" * 1048576, 8)
    raise AssertionError("over limit admitted")
except urllib.error.HTTPError as e:
    assert e.code == 400
    print("over limit rejected", flush=True)
for goal in map(int, sys.argv[1:]):
    s = document(goal)
    print("request", goal, length(s), flush=True)
    t, p = ask(s, 64)
    assert p == goal and t.strip() == "816927 475203 639158", (p, goal, t)
    print(
        "retrieval", goal, [k in t for k in ["816927", "475203", "639158"]], flush=True
    )
