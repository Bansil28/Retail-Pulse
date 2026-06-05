# ====================================
# STAGE 1 - BUILDER
# ====================================

FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirement.txt .

RUN pip install --no-cache-dir \
    --user \
    -r requirement.txt

# ====================================
# STAGE 2 - FINAL IMAGE
# ====================================

FROM python:3.11-slim

WORKDIR /app

# Copy installed packages
COPY --from=builder /root/.local /root/.local

ENV PATH=/root/.local/bin:$PATH

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]