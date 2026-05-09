


Implementing the **GoodVibe** neuron-level fine-tuning method from the provided research paper on an open-weight model like Gemma (e.g., Gemma-2B or Gemma-7B) requires a custom PyTorch training script. Because this is a highly specific, novel method (not natively supported by standard PEFT libraries like Hugging Face's `peft`), you will have to implement the gradient tracking and custom weight updates yourself. 

Based directly on the methodology detailed in Sections 3 and 4 of the paper, here is a step-by-step guide and implementation blueprint for achieving this with Gemma and the CyberNative dataset.

---

### Phase 1: Security Neuron Identification (Section 3.3 & 4.1)

First, you need to find which specific "neurons" (rows in the linear layers of the Transformer) are responsible for security-related reasoning. 

**1. Prepare the Classification Dataset:**
Take the CyberNative dataset and format it for binary classification. The model must predict whether a snippet is secure (label `"1"`) or insecure (label `"0"`).
*   **Prompt template:** `Review the following code and determine if it is secure. Reply with only 1 for secure or 0 for insecure.\n\n{code_snippet}\n\nDecision: `

**2. Attach Backward Hooks:**
To compute the Importance Score ($I_{l,i}$ from Equation 1), you need to intercept the gradients of the loss with respect to the output of every linear layer.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "google/gemma-2b" # or your specific Gemma variant
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

# 1. Dictionary to store aggregated gradients
neuron_importances = {}

# 2. Hook function (Equation 8 implementation)
def get_activation_gradient_hook(layer_name):
    def hook(module, grad_input, grad_output):
        # grad_output[0] shape: (Batch, SequenceLength, HiddenDim)
        # Calculate mean absolute gradient across Batch and Sequence
        mean_abs_grad = grad_output[0].detach().abs().mean(dim=(0, 1))
        
        if layer_name not in neuron_importances:
            neuron_importances[layer_name] = mean_abs_grad.cpu()
        else:
            neuron_importances[layer_name] += mean_abs_grad.cpu()
    return hook

# 3. Register hooks on Gemma's linear layers
handles =[]
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        # Target attention and MLP layers (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
        handles.append(module.register_full_backward_hook(get_activation_gradient_hook(name)))
```

**3. Run the Evaluation Task:**
Pass your dataset through the model. Extract the logits for the final token, isolate the ASCII tokens `"0"` and `"1"`, compute Cross-Entropy Loss, and backpropagate. The hooks will automatically aggregate the gradients. 
*Note: Section 4.1 states you should accumulate gradients in CPU memory to save GPU VRAM.*

**4. Select Top-k Neurons:**
After processing the dataset, average the importance scores by the number of samples. For each layer, select the indices of the top-$k$ highest values. Save these indices to disk.

---

### Phase 2: Cluster-based Security Optimization (Section 3.4 & 4.2)

Now that you have the target neuron indices for each layer, you need to cluster them and create a custom fine-tuning setup.

**1. Neuron Clustering:**
For the selected top-$k$ neurons in a given layer, cluster them using $k$-means. According to Section 4.2, use silhouette scoring to ensure you don't get degenerate clusters (skip clustering for that layer if the score is too low).

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def cluster_neurons(features, num_clusters=8, threshold=0.1):
    # features: gradient importance profiles or weights of the top-k neurons
    kmeans = KMeans(n_clusters=num_clusters)
    labels = kmeans.fit_predict(features)
    
    # Fallback mechanism mentioned in 4.2
    if silhouette_score(features, labels) < threshold:
         return None # Skip clustering, treat individually
    return labels
```

**2. Custom Layer Implementation:**
Standard PyTorch does not allow you to update only *specific rows* of a frozen weight matrix while sharing parameters across clusters without a custom implementation. You must replace the target `nn.Linear` layers with a custom adapter.

Here is how you mathematically replicate Equation 6 ($W_l = W_l^{base} + \Delta W_l$) efficiently:

```python
import torch.nn as nn

class ClusteredNeuronAdapter(nn.Module):
    def __init__(self, base_linear, top_k_indices, cluster_labels, num_clusters):
        super().__init__()
        self.base_linear = base_linear
        # Freeze base weights
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False
            
        self.top_k_indices = torch.tensor(top_k_indices, dtype=torch.long)
        self.cluster_labels = torch.tensor(cluster_labels, dtype=torch.long)
        
        # U_l matrix: Trainable cluster updates (Num_clusters x Input_Dim)
        self.cluster_updates = nn.Parameter(
            torch.zeros((num_clusters, base_linear.in_features))
        )
        # Initialize updates to zero so it starts acting exactly like the base model

    def forward(self, x):
        # 1. Standard forward pass
        base_out = self.base_linear(x)
        
        # 2. Construct Delta W on the fly
        # Map the cluster update vectors to their corresponding top-k neurons
        delta_w_rows = self.cluster_updates[self.cluster_labels] 
        
        # Calculate the delta output only for the selected neurons
        # x shape: (B, T, d_in), delta_w_rows shape: (k, d_in)
        # delta_out shape will be (B, T, k)
        delta_out = F.linear(x, delta_w_rows)
        
        # 3. Add the delta output to the base output at the specific neuron indices
        # We scatter/add the delta updates into the specific dimension features
        final_out = base_out.clone()
        final_out[..., self.top_k_indices] += delta_out
        
        return final_out
```

**3. Replace Modules in Gemma:**
Iterate through your model, and wherever you have top-$k$ neurons identified, wrap the `nn.Linear` in your `ClusteredNeuronAdapter`.

**4. Fine-Tuning Task:**
*   **Data:** Filter the CyberNative dataset so you are **only** using the *prompt-secure code* pairs (Equation 5).
*   **Loss:** Standard Causal Language Modeling (Next-token prediction).
*   **Hyperparameters (from Section 4.2):** 
    *   Optimizer: AdamW
    *   Learning Rate: $1 \times 10^{-4}$
    *   Schedule: Cosine with a 0.1 warmup ratio.
    *   Epochs: 2
    *   Precision: BF16 with Gradient Checkpointing.

### Phase 3: Folding Parameters Back (Inference)

Once training is complete, you will fold the trained `cluster_updates` ($U_l$) back into the base weights ($W_l$) so the model returns to a standard Hugging Face architecture for fast inference.

```python
with torch.no_grad():
    for name, module in model.named_modules():
        if isinstance(module, ClusteredNeuronAdapter):
            # Expand cluster updates to top-k rows
            expanded_updates = module.cluster_updates[module.cluster_labels]
            
            # Add into base weights (Eq 6)
            module.base_linear.weight[module.top_k_indices] += expanded_updates
            
            # Replace the adapter with the updated base layer in the model tree
            # (Requires standard PyTorch submodule replacement logic)
```

By following this workflow, you will train a highly parameter-efficient model (as Section 4 notes, GoodVibe utilizes 4,700x fewer trainable parameters than full fine-tuning) that generates secure code by default, while fully preserving Gemma's base coding capabilities.