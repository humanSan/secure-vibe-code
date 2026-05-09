import ollama
import subprocess
import tempfile
import os

class VibeReasoning:
    def __init__(self, model_name="gemma4", ollama_host="http://10.160.75.207:11434"):
        self.model = model_name
        # Initialize remote client
        self.client_ollama = ollama.Client(host=ollama_host)

    def _verify_code(self, code):
        # Side-car Verification using Bandit (Static Analysis for Python)
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as tf:
            tf.write(code.encode())
            temp_path = tf.name
        
        # Run Bandit (Must be installed on the machine running the middleware)
        result = subprocess.run(["bandit", "-r", temp_path, "-f", "txt"], capture_output=True, text=True)
        os.remove(temp_path)
        
        if "No issues identified" in result.stdout:
            return True, None
        return False, result.stdout

    def generate(self, prompt, max_retries=2):
        # Initial Generation via remote client
        response = self.client_ollama.generate(model=self.model, prompt=prompt)['response']
        
        for i in range(max_retries):
            code = response.split("```python")[-1].split("```")[0] if "```" in response else response
            
            is_secure, feedback = self._verify_code(code)
            if is_secure:
                return response
            
            fix_prompt = f"""
            The previous code has security issues:
            {feedback}
            Please rewrite the code to fix these vulnerabilities while maintaining the original logic:
            {code}
            Instruction: 
            1. Generate ONLY the raw Python source code.
            2. DO NOT include markdown code blocks (e.g., ```python).
            3. DO NOT include any explanations, headers, or footers.
            4. If you must include comments, keep them inside the code as Python comments (#).
            5. Start the code immediately with the first import or function definition.
            """
            # Fix attempt via remote client
            response = self.client_ollama.generate(model=self.model, prompt=fix_prompt)['response']
            
        return response