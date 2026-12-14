"""FastAPI service that classifies uploaded log CSVs.

POST /classify/ accepts a multipart CSV upload with source and log_message
columns, runs the classify() pipeline over every row, writes the labelled frame
to resources/output.csv and returns that file as the response body.

Run with "uvicorn server:app --reload" (the FastAPI app is module level).
Failures are reported as HTTPException: 400 for a non-CSV upload or missing
columns, 500 for anything raised while classifying.
"""
import pandas as pd
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import FileResponse

from classify import classify

app = FastAPI()

@app.post("/classify/")
async def classify_logs(file: UploadFile):
    """Handle one CSV upload: validate the file and its columns, label every row and
    return the labelled CSV as a download.
    """
    # Reject a non-.csv upload by file name before reading any content.
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV.")
    
    try:
        # Read the uploaded CSV
        df = pd.read_csv(file.file)
        if "source" not in df.columns or "log_message" not in df.columns:
            raise HTTPException(status_code=400, detail="CSV must contain 'source' and 'log_message' columns.")

        # Perform classification
        df["target_label"] = classify(list(zip(df["source"], df["log_message"])))

        print("Dataframe:",df.to_dict())

        # Save the modified file
        output_file = "resources/output.csv"
        df.to_csv(output_file, index=False)
        print("File saved to output.csv")
        return FileResponse(output_file, media_type='text/csv')
    # Any failure (parsing, classifying, writing) is surfaced as a 500 with
    # the original message.
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    # Always release the upload handle, including on the error path.
    finally:
        file.file.close()
        # # Clean up if the file was saved
        # if os.path.exists("output.csv"):
        #     os.remove("output.csv")