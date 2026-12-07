# Fastapi
from fastapi import FastAPI,Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #UI With The help of jinja
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

#initialize our fast app
app = FastAPI(title = "Text Summarizer App", description = "Text Summarization using T5", version = "1.0")

#Load Our Model & Tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

# Device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)

#Templating
templates = Jinja2Templates(directory=".") #Hamari html file isi folder may hai 

#Input schema for dialogue => String
class DialogueInput(BaseModel):
    dialogue : str

def clean_data(text):
    text = re.sub(r"\r\n"," ",text) #Lines
    text = re.sub(r"\s+"," ",text) #Spaces
    text = re.sub(r"<.*?>"," ",text) # html Tags <p> <h1>
    text = text.strip().lower()
    return text

def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) # Clean

    #Tokenize
    
    inputs = tokenizer(
        dialogue,
        padding = "max_length",
        max_length = 512,
        truncation = True,
        return_tensors = "pt"  #return pytorch tensors
    ).to(device)

    #Genrate the Summary => Token ids
    model.to(device)
    targets = model.generate(
        input_ids = inputs["input_ids"],
        attention_mask = inputs["attention_mask"],
        max_length = 150,
        num_beams = 4, # 4 diff output genrate karega or unme say best return karega.
        early_stopping = True # jaise he hame 4output mil jaye stop kar do.
    )

    # Token ids convert into summary
    #Decode the output
    summary = tokenizer.decode(targets[0],skip_special_tokens = True) # jo hamare special tokens hai jasie eos start tab space in sabko skip kardo.
    return summary

#API Endpoints
@app.post("/summarize/")
async def create_item(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary":summary}

@app.get("/",response_class = HTMLResponse)
async def create_item(request: Request):
    return templates.TemplateResponse(
    request=request,
    name="index.html",
    context={"request": request}
)