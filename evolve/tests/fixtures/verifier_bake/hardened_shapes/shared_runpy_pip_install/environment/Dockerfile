FROM registry.example.com/tb2-verifier-base:v1

# The base image carries /opt/verifier, a venv with pytest that the solver may use as well.
WORKDIR /app
RUN printf 'hello\nworld\n' > /app/input.txt
