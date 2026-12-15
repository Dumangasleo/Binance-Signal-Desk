FROM python:3.11-slim

WORKDIR /app

# I-copy ug install ang dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# I-copy ang tibuok project (dashboard.py, signaldesk/, models/, .streamlit/)
COPY . .

# Default port sa Streamlit
EXPOSE 8501

# Command para mo-andar ang dashboard
CMD ["streamlit", "run", "dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]