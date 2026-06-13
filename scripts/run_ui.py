import os
import sys
import subprocess
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

def install_dependencies():
    try:
        import fastapi
        import uvicorn
    except ImportError:
        print("Required dependencies (fastapi, uvicorn) not found in the environment.")
        print("Auto-installing fastapi and uvicorn via pip...")
        try:
            # Run pip install using the active python interpreter to keep it inside the virtual environment
            subprocess.check_call([sys.executable, "-m", "pip", "install", "fastapi", "uvicorn"])
            print("Dependencies installed successfully!\n")
        except Exception as e:
            print(f"Error: Failed to install dependencies: {e}")
            print("Please run manually: .venv\\Scripts\\pip.exe install fastapi uvicorn")
            sys.exit(1)
            
    # Check if Ollama is running locally first to avoid trying to install llama-cpp-python
    import urllib.request
    import json
    ollama_running = False
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as response:
            if response.status == 200:
                data = json.loads(response.read().decode('utf-8'))
                models = [m["name"] for m in data.get("models", [])]
                if models:
                    print(f"Ollama detected running locally with models: {', '.join(models)}.")
                    print("Skipping llama-cpp-python installation as Ollama is ready to handle inference.\n")
                    ollama_running = True
    except Exception:
        pass

    if not ollama_running:
        # Auto-install llama-cpp-python if GGUF model is present
        default_gguf = r"C:\Users\learn\AI\Models\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
        if os.path.exists(default_gguf):
            try:
                import llama_cpp
            except ImportError:
                print("Detected local GGUF model Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf.")
                print("Auto-installing llama-cpp-python via pip...")
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "llama-cpp-python"])
                    print("llama-cpp-python installed successfully!\n")
                except Exception as e:
                    print(f"Warning: Failed to install llama-cpp-python: {e}")
                    print("To run the local GGUF Llama model, please install it manually:")
                    print("  .venv\\Scripts\\pip.exe install llama-cpp-python")

def main():
    # Ensure dependencies are available
    install_dependencies()
    
    import uvicorn
    
    print("=" * 60)
    print("            WAKEEL SAAB - WEB UI CONSOLE SERVER              ")
    print("=============================================================")
    print("Starting Web Server...")
    print("Local URL: http://127.0.0.1:8000")
    print("Press Ctrl+C to terminate.")
    print("=" * 60)
    print()
    
    # Run uvicorn on localhost port 8000, pointing to ui/server.py app
    # reload=True is omitted when loading relative folders inside parent search scopes to avoid multiprocessing loops in Windows
    uvicorn.run("ui.server:app", host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    main()
