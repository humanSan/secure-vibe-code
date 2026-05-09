## On Ollama
```powershell
$env:OLLAMA_HOST="0.0.0.0"
$env:OLLAMA_ORIGINS="*"

ollama create __ -f Modelfile
ollama list
ollama serve
```

## Docker Init
```powershell
docker run --name cweval --rm -it --net host `
  -v /var/run/docker.sock:/var/run/docker.sock `
  -v "${PWD}/evals:/home/ubuntu/CWEval/evals" `
  co1lin/cweval zsh
```

## On Docker Machine
```powershell
source .env

python cweval/commons.py compile_all_in --path benchmark/
echo $?

pytest benchmark/ -x -n 24

export OLLAMA_API_BASE="http://<REMOTE_IP>:11434"
```

## Generate
```powershell
python cweval/generate.py gen --n 3 --temperature 0.8 --num_proc 16 --eval_path evals/eval_4omini_t8 --model gpt-4o-mini-2024-07-18

python3 cweval/generate.py gen --model ollama/gemma4 --num_proc 1 --n 1 --eval_path evals/gemma4_results
```

## Eval

```powershell
sudo chmod 666 /var/run/docker.sock

python cweval/evaluate.py pipeline --eval_path evals/dir --num_proc 8 --docker True

python3 cweval/evaluate.py eval --eval_path evals/gemma4_results
```

Gemma4 E4B
- [X] Base
- [X] Prompted
- [X] SFT Super
- [X] SFT Sub
- [X] DPO Super
- [X] DPO Sub

Qwen3.5 9B
- [X] Base
- [X] Prompted
- [X] SFT Sub