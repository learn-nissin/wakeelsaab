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
        import google.genai
    except ImportError:
        print("Required dependencies not found in the environment.")
        print("Auto-installing fastapi, uvicorn, and google-genai via pip...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "fastapi", "uvicorn", "google-genai"])
            print("Dependencies installed successfully!\n")
        except Exception as e:
            print(f"Error: Failed to install dependencies: {e}")
            print("Please run manually: .venv\\Scripts\\pip.exe install fastapi uvicorn google-genai")
            sys.exit(1)

def main():
    # Set hybrid mode environment variable
    os.environ["WAKEELSAAB_MODE"] = "hybrid"
    
    # Ensure dependencies are available
    install_dependencies()
    
    import uvicorn
    
    print("=" * 60)
    print("         WAKEEL SAAB - WEB UI CONSOLE SERVER (HYBRID)        ")
    print("=============================================================")
    print("Starting Web Server in HYBRID Mode...")
    print("Local URL: http://127.0.0.1:8000")
    print("Using Local Ollama (llama3.1:latest) for query reconstruction.")
    print("Using Gemini API (gemini-2.5-flash) for answer generation.")
    print("Press Ctrl+C to terminate.")
    print("=" * 60)
    print()
    
    # Run uvicorn server
    uvicorn.run("ui.server:app", host="127.0.0.1", port=8000, log_level="info")

if __name__ == "__main__":
    main()
