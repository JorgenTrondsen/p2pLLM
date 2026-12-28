"""prompts.py TOKENIZER PROMPTS.jsonl > PROMPTS.txt: each line's "prompt" in the model's chat template, as token ids. A line's
other keys go to the template ("enable_thinking": false)"""
import json
import sys

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
for line in open(sys.argv[2]):
    options = json.loads(line)
    chat = [{"role": "user", "content": options.pop("prompt")}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **options)
    print(*tokenizer(text, add_special_tokens=False)["input_ids"])
