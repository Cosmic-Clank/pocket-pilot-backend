# Pocket Pilot Backend API

FastAPI server for receipt OCR processing using OpenAI Vision API.

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file in the `backend/` directory:

```
OPENAI_API_KEY=your_openai_api_key_here
```

Get your API key from [OpenAI Platform](https://platform.openai.com/api-keys).

### 3. Run the Server

```bash
uvicorn main:app --reload
```

The server will start on `http://localhost:8000`

## API Endpoints

### POST `/api/process-receipt`

Process a receipt image and extract structured data using OpenAI Vision API.

**Request:**

```json
{
	"receipt_base64": "base64_encoded_image_string",
	"user_id": "user_id_string"
}
```

**Response:**

```json
{
	"user_id": "user_id_string",
	"title": "Vendor Name",
	"amount": 87.45,
	"category": "groceries",
	"type": "expense",
	"transaction_date": "2024-01-15",
	"notes": "Optional notes",
	"receipt_url": null,
	"vendor": "Vendor Name",
	"ocr_confidence": 0.95
}
```

**Error Response:**

```json
{
	"detail": "Error message"
}
```

### GET `/health`

Health check endpoint.

**Response:**

```json
{
	"status": "healthy"
}
```

## Notes

-   The API expects base64-encoded JPEG images
-   OCR confidence is normalized to a 0-1 scale
-   `receipt_url` is returned as null; it's set on the frontend after uploading to Supabase Storage
-   All monetary amounts are parsed as floats
-   Dates are returned in ISO format (YYYY-MM-DD)

## Development

Enable hot-reload by running with `--reload`:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

To expose to other machines (for mobile testing):

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then update the frontend fetch URL from `localhost` to your machine's IP address.
