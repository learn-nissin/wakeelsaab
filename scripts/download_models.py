import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("Error: huggingface_hub library not found. Please ensure dependencies are installed.")
    sys.exit(1)

def download_model(repo_id: str, target_dir: Path, token: str = None) -> bool:
    print(f"\n{'='*60}")
    print(f"Downloading {repo_id}")
    print(f"Target location: {target_dir}")
    print(f"{'='*60}")
    
    target_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            token=token,
            local_dir_use_symlinks=False
        )
        print(f"Successfully downloaded {repo_id} to {target_dir}!")
        return True
    except Exception as e:
        print(f"Error downloading {repo_id}: {e}")
        return False

def main():
    base_dir = Path(r"C:\Users\learn\AI\Models")
    
    print("WakeelSaab Offline Model Downloader")
    print("==================================")
    
    # Prompt for HF token for gated models
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("Note: Gated models like google/gemma-2-2b-it require a Hugging Face Access Token.")
        print("Accept model terms at https://huggingface.co/google/gemma-2-2b-it")
        print("Generate a token at https://huggingface.co/settings/tokens")
        hf_token = input("Enter Hugging Face User Access Token (press Enter to skip Gemma-2B): ").strip()
        if not hf_token:
            hf_token = None
            
    # 1. Download InLegal-Sbert (Public)
    inlegalbert_dir = base_dir / "InLegal-Sbert"
    download_model("bhavyagiri/InLegal-Sbert", inlegalbert_dir)
    
    # 2. Download CrossEncoder (Public)
    cross_encoder_dir = base_dir / "ms-marco-MiniLM-L-6-v2"
    download_model("cross-encoder/ms-marco-MiniLM-L-6-v2", cross_encoder_dir)
    
    # 3. Download Gemma-2B-it (Gated, optional)
    if hf_token:
        gemma_dir = base_dir / "gemma-2-2b-it"
        download_model("google/gemma-2-2b-it", gemma_dir, token=hf_token)
    else:
        print("\nSkipping gated model google/gemma-2-2b-it (no token provided).")
        print("You can rerun this script later with your token to download Gemma-2B-it.")
        
    print("\nDownloader finished!")

if __name__ == "__main__":
    main()
