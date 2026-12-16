FROM tensorflow/tensorflow:2.15.0-jupyter
WORKDIR /tf/proyecto
ENV PYTHONPATH=/tf/proyecto
ENV GRADIO_SERVER_NAME=0.0.0.0
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860 8888
CMD ["python", "-m", "app.app"]
