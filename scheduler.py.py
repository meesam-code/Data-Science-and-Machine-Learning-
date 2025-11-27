import schedule
import time
from pipeline import run_pipeline

def job():
    print("\nRunning scheduled pipeline...")
    run_pipeline()

# Schedule: every day at 09:00 AM
schedule.every().day.at("09:00").do(job)

print("Schedule runner started. Pipeline will run daily at 09:00 AM.")

while True:
    schedule.run_pending()
    time.sleep(10)
