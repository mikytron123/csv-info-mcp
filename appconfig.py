import environ
from dotenv import load_dotenv


@environ.config(prefix="")
class AppConfig:
    llama_cpp_host: str = environ.var(default="localhost")
    llama_cpp_port: str = environ.var(default="9931")
    llama_cpp_model: str = environ.var(default="Qwen/Qwen3-4B-GGUF:Q5_K_M")


load_dotenv()
config = environ.to_config(AppConfig)
