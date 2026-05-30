import os
from transformers import AutoTokenizer, GPT2LMHeadModel

from models.parser_model.interface import ModelAInterface as ModelA
from models.solver_model.interface import ModelBInterface as ModelB


BASE_DIR = os.path.dirname(os.path.dirname(__file__))


def resolve(path):
    return os.path.join(BASE_DIR, path)


def load_modelA(path):
    path = resolve(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = GPT2LMHeadModel.from_pretrained(path)
    return ModelA(model=model, tokenizer=tokenizer)


def load_modelB(path):
    path = resolve(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = GPT2LMHeadModel.from_pretrained(path)
    return ModelB(model=model, tokenizer=tokenizer)
