import torch
from model import miniGPT
from tokenization import ShakespeareData
import configparser


config = configparser.ConfigParser()

config.read("config.cfg")
BLOCK_SIZE = config["model"].getint("BLOCK_SIZE")
DEVICE = config["model"]["DEVICE"]

dataset = ShakespeareData(32)
model = miniGPT(dataset.getVocabSize(), block_size = BLOCK_SIZE, device=DEVICE)

temp = torch.randn(1, 30, device=DEVICE).long() % dataset.getVocabSize()

model(temp)

with torch.profiler.profile(
    activities=[ torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    profile_memory= True,
    record_shapes= True
) as prof:
    model(temp)

prof.export_chrome_trace("./src/trace.json")