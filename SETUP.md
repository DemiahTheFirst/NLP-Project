# Setup

Assumes the DataLab PyTorch (LLM Focus) image, which provides CUDA torch, Hugging Face and LangChain. The dashboard renders without a GPU, but a Refresh runs Qwen3 and needs one. Run everything from the project root.

## 1. One-time setup

Paste this block, then edit `.env` with your real keys:

```bash
# GPU visible and torch sees CUDA
nvidia-smi && python -c "import torch; print('cuda:', torch.cuda.is_available())"

# persistent model cache (~16 GB); point at persistent storage if $HOME is ephemeral
export HF_HOME="$HOME/hf_cache"
echo 'export HF_HOME="$HOME/hf_cache"' >> ~/.bashrc

# install deps; torch is unpinned so it does not override the image's CUDA build
pip install -r requirements.txt

# secrets
cat > .env <<'EOF'
NEWSAPI_KEY=your_key
FINNHUB_KEY=your_key
SEC_USER_AGENT="Your Name your-email@domain.com"
EOF
nano .env
```

## 2. Run (two terminals)

Terminal 1, the app:

```bash
python -m streamlit run app.py --server.headless true --server.fileWatcherType none
```

Terminal 2, a public URL with no inbound firewall change:

```bash
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
chmod +x cloudflared
./cloudflared tunnel --url http://localhost:8501
```

Open the printed `trycloudflare.com` address. The dashboard is empty until you press Refresh in the sidebar, which runs the agent; the collect checkbox decides whether that run hits the APIs or reuses the stored raw data. The first refresh downloads the models and is slow; later runs reuse the cache.

If the box has jupyter-server-proxy instead of using the tunnel, append `/proxy/8501/` to your Jupyter URL and start Streamlit with `--server.enableCORS false --server.enableXsrfProtection false --server.baseUrlPath=<your-proxy-path>` added to the command in Terminal 1.
