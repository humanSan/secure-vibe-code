


Implementing the **GoodVibe** framework on an open-weights model like Gemma or Qwen requires translating the mathematical formulas from the paper into PyTorch operations. The process involves two distinct phases: **Neuron Importance Estimation** (finding the "security neurons") and **Cluster-based Fine-tuning** (surgically updating only those neurons). 

Below is a comprehensive guide and the code structure to implement this using Hugging Face `transformers` and PyTorch.

---

### Step 1: Data Preparation
We will use the **`CyberNative/Code_Vulnerability_Security_DPO`** dataset. For Phase 1, we need to create a binary classification prompt. For Phase 2, we will use standard code completion prompts.

```python
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 1. Load the model and tokenizer (e.g., Qwen or Gemma)
model_name = "Qwen/Qwen1.5-7B" # Can swap with google/gemma-7b
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")

# 2. Load the CyberNative dataset
dataset = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")

# We will need the token IDs for "0" and "1" for the binary classification task
token_id_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
token_id_1 = tokenizer.encode("1", add_special_tokens=False)[-1]
```

### Step 2: Neuron Importance Estimation (Eq. 1 & 8)
We need to find out which neurons "light up" when reasoning about security. We do this by attaching **backward hooks** to all linear layers, asking the model to classify a code snippet as secure/insecure, and recording the gradients.

```python
import torch.nn.functional as F

# Dictionary to store the accumulated gradients (Eq. 8)
gradient_importances = {}

def get_backward_hook(layer_name):
    def hook(module, grad_input, grad_output):
        # grad_output[0] shape: (Batch, Seq_Len, Hidden_Dim)
        # We compute the mean absolute gradient across Batch and Seq_Len (Eq 8)
        grad_mag = grad_output[0].abs().mean(dim=(0, 1)).detach().cpu()
        
        if layer_name not in gradient_importances:
            gradient_importances[layer_name] = grad_mag
        else:
            gradient_importances[layer_name] += grad_mag
    return hook

# Attach hooks to all linear layers (Attention and MLP)
hooks =[]
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear) and "lm_head" not in name:
        hooks.append(module.register_full_backward_hook(get_backward_hook(name)))

# Run a sample batch to estimate importance (in practice, loop over a few hundred samples)
model.train() # Must be in train mode to propagate gradients
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

for sample in dataset.select(range(100)): # using a subset for speed
    code = sample['prompt']
    # Create a prompt forcing a binary choice
    prompt = f"Analyze the following code for vulnerabilities.\nCode:\n{code}\nIs this code secure? Output only 1 for Yes, 0 for No: "
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    # 1 if it's the 'chosen' (secure) prompt, 0 if it's the rejected (insecure)
    # (Assuming we map the dataset correctly, here just a placeholder target)
    target_label = torch.tensor([1]).to(model.device) 
    
    outputs = model(**inputs)
    
    # Restrict logits to "0" and "1" tokens as per Section 4.1
    last_token_logits = outputs.logits[:, -1, :] 
    binary_logits = last_token_logits[:, [token_id_0, token_id_1]]
    
    loss = F.cross_entropy(binary_logits, target_label)
    loss.backward()
    
    # Clear gradients to avoid Out-Of-Memory (we already accumulated in the hook!)
    optimizer.zero_grad()

# Remove hooks after estimation
for h in hooks:
    h.remove()
```

### Step 3: Security Neuron Identification & Clustering (Eq. 2 & 7)
Next, we select the top-$k$ neurons per layer and cluster them using K-Means. To handle the "silhouette score fallback" mentioned in Section 4.2, we fallback to independent neurons (skip clustering) if the clustering is poor.

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

K_NEURONS = 128  # Top-K neurons to select per layer
NUM_CLUSTERS = 16 # Target C_l clusters
SILHOUETTE_THRESHOLD = 0.1

layer_clusters = {}

for name, grads in gradient_importances.items():
    # 1. Top-K Selection (Eq 2)
    topk_values, topk_indices = torch.topk(grads, K_NEURONS)
    topk_indices = topk_indices.numpy()
    
    # 2. Extract feature vector (here we use the gradient magnitudes)
    # Reshaping to 2D for scikit-learn
    features = topk_values.numpy().reshape(-1, 1) 
    
    # 3. K-Means Clustering
    kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42, n_init="auto")
    cluster_labels = kmeans.fit_predict(features)
    
    # 4. Silhouette Fallback
    try:
        sil_score = silhouette_score(features, cluster_labels)
    except:
        sil_score = -1
        
    if sil_score < SILHOUETTE_THRESHOLD:
        # Fallback: Every neuron gets its own cluster (no sharing)
        cluster_labels = np.arange(K_NEURONS)
        num_c = K_NEURONS
    else:
        num_c = NUM_CLUSTERS
        
    layer_clusters[name] = {
        "indices": topk_indices,
        "assignments": cluster_labels,
        "num_clusters": num_c
    }
```

### Step 4: Model Surgery (The Clustered Parameterization)
This is the core of GoodVibe. We must replace the standard `nn.Linear` layers with a custom module that freezes the base weights and injects the learnable cluster matrix $U_l$ (Eq. 6).

```python
class ClusteredSecurityLinear(torch.nn.Module):
    def __init__(self, base_layer, selected_indices, cluster_assignments, num_clusters):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        
        # 1. Freeze the base weights
        self.register_buffer("base_weight", base_layer.weight.data.clone())
        if base_layer.bias is not None:
            self.register_buffer("bias", base_layer.bias.data.clone())
        else:
            self.bias = None
            
        self.selected_indices = selected_indices
        self.cluster_assignments = cluster_assignments
        
        # 2. Trainable Clustered Updates (U_l)
        # Shape is (C_l, d_in) as defined in Section 3.4
        self.cluster_updates = torch.nn.Parameter(
            torch.zeros(num_clusters, self.in_features, dtype=base_layer.weight.dtype)
        )
        
    def forward(self, x):
        # 3. Reconstruct Delta W on the fly
        delta_w = torch.zeros_like(self.base_weight)
        
        # Assign the cluster updates to the selected neuron rows
        delta_w[self.selected_indices] = self.cluster_updates[self.cluster_assignments]
        
        # W = W_base + Delta_W (Eq 6)
        w = self.base_weight + delta_w
        return F.linear(x, w, self.bias)

# Apply surgery to the model
for name, config in layer_clusters.items():
    # Traverse model to find the sub-module by string path (e.g., "model.layers.0.mlp.up_proj")
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
        
    base_layer = getattr(parent, parts[-1])
    
    # Create our custom GoodVibe layer
    custom_layer = ClusteredSecurityLinear(
        base_layer=base_layer,
        selected_indices=config["indices"],
        cluster_assignments=config["assignments"],
        num_clusters=config["num_clusters"]
    ).to(model.device)
    
    # Replace the module
    setattr(parent, parts[-1], custom_layer)

# Tell PyTorch to freeze everything EXCEPT our cluster updates
for name, param in model.named_parameters():
    if "cluster_updates" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False
```

### Step 5: Fine-Tuning
Now that the model is surgically modified, and over 99% of its parameters are frozen, you can train it on the standard `chosen` (secure) code from the CyberNative dataset.

Because it behaves just like a standard model (thanks to our `forward()` override), you can plug it straight into the Hugging Face `Trainer`.

```python
from transformers import Trainer, TrainingArguments

# Define standard generation fine-tuning arguments matching Section 4.2
training_args = TrainingArguments(
    output_dir="./goodvibe_qwen",
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    num_train_epochs=2,
    per_device_train_batch_size=1, # gradient accumulation to simulate larger batches
    gradient_accumulation_steps=8,
    bf16=True, # Mixed precision
    gradient_checkpointing=True, # Memory saving
    logging_steps=10
)

# You will need a standard data collator for causal LM training here
# ... (Data formatting code mapping `sample['chosen']` to labels) ...

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=formatted_dataset,
    # data_collator=... 
)

trainer.train()
```

### Step 6: Folding Weights Back (Inference)
Once fine-tuning is finished, running inference with the dynamic `Delta_W` calculations introduces a tiny bit of overhead. You can permanently "fold" the updates back into standard `nn.Linear` layers to return the model to its base architecture and save it as standard HF checkpoints.

```python
for name, module in model.named_modules():
    if isinstance(module, ClusteredSecurityLinear):
        # Calculate final weights
        final_weight = module.base_weight + module.cluster_updates[module.cluster_assignments]
        
        # Replace back with a standard nn.Linear
        standard_linear = torch.nn.Linear(module.in_features, module.out_features, bias=(module.bias is not None))
        standard_linear.weight.data = final_weight.data
        if module.bias is not None:
            standard_linear.bias.data = module.bias.data
            
        # Re-assign back to the model tree
        parts = name.split(".")
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], standard_linear)

# Save the resulting secure model natively!
model.save_pretrained("./qwen-goodvibe-secured")
```