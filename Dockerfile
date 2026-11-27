FROM tensorflow/tensorflow:2.15.0-jupyter
WORKDIR /tf/proyecto
ENV PYTHONPATH=/tf/proyecto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860 8888
CMD ["python", "-m", "app.app"]
