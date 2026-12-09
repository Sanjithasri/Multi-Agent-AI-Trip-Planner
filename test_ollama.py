from agents import get_llm
from main import check_ollama


if __name__ == "__main__":
    check_ollama()
    answer = get_llm().call("Reply with exactly: Ollama is working.")
    print(answer)
