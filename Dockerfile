FROM tensorflow/tensorflow:2.15.0-jupyter
WORKDIR /tf/proyecto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--allow-root", "--no-browser"]
