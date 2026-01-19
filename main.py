import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from openai import OpenAI
import json
from dotenv import load_dotenv

load_dotenv()

# Initialize FastAPI app
app = FastAPI(title="Pocket Pilot API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client
client = OpenAI()

# Request model


class ProcessReceiptRequest(BaseModel):
    receipt_base64: str

# Response model


class ProcessReceiptResponse(BaseModel):
    title: str
    amount: float
    category: str
    type: str
    transaction_date: str
    notes: str | None
    receipt_url: str | None
    vendor: str | None
    ocr_confidence: float | None

# Health check endpoint


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Pocket Pilot API is running"}

# Process receipt endpoint


@app.post("/api/process-receipt", response_model=ProcessReceiptResponse)
async def process_receipt(request: ProcessReceiptRequest):
    """
    Process a receipt image using OpenAI Vision API to extract expense details.

    Args:
        request: Contains base64-encoded receipt image

    Returns:
        Extracted expense data with OCR confidence score
    """
    try:
        if not request.receipt_base64:
            raise HTTPException(
                status_code=400, detail="receipt_base64 is required")

        today_date = datetime.datetime.now(
            datetime.timezone(datetime.timedelta(hours=4))).isoformat()

        response = client.responses.parse(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text",
                            "text": f'''Todays date is {today_date} Extract the following fields from the receipt image: title (Like Grocery shopping, Car Petrol, Hangout with friends, etc.), amount, category ('choose from: transport
entertainment
groceries
food
shopping
bills
health
education
other), type (expense/income), transaction_date (ISO 8601 with time format. If no date is found, use todays date, do not leave it empty), notes (dont leave it empty), receipt_url (always null), vendor, ocr_confidence (a confidence score based on your confidence of the extracted data, from 0-1). Return the data in JSON format.'''},
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{request.receipt_base64}",
                        },
                    ],
                }  # type: ignore
            ],
            text_format=ProcessReceiptResponse
        )

        extracted_data = response.output_parsed

        return extracted_data

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500, detail="Failed to parse receipt data")
    except Exception as e:
        print(f"Error processing receipt: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Error processing receipt: {str(e)}")

# Root endpoint


@app.get("/")
async def root():
    return {
        "message": "Welcome to Pocket Pilot API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "process_receipt": "/api/process-receipt"
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
