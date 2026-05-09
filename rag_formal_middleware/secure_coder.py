
import ollama
import chromadb # Simple vector DB for RAG

class SecureCoder:
    def __init__(self, model_name="gemma4", ollama_host="http://10.160.75.207:11434"):
        self.model = model_name
        # Initialize remote client
        self.client_ollama = ollama.Client(host=ollama_host)
        
        # Local Vector DB setup
        self.client_chroma = chromadb.Client()
        self.collection = self.client_chroma.get_or_create_collection(name="python_cwes")        
        
        if self.collection.count() == 0:
            self._load_cwe_database()

    def _load_cwe_database(self):
        
        cwes = [
                    {"id": "CWE-79", "desc": "Cross-Site Scripting (XSS): Neutralize all user-controllable input before web page generation."},
                    {"id": "CWE-89", "desc": "SQL Injection: Use parameterized queries or ORMs; never concatenate raw strings into SQL."},
                    {"id": "CWE-352", "desc": "CSRF: Implement anti-forgery tokens for all state-changing requests."},
                    {"id": "CWE-862", "desc": "Missing Authorization: Perform access control checks on every server-side resource."},
                    {"id": "CWE-787", "desc": "Out-of-bounds Write: Use memory-safe functions and strictly validate buffer boundaries."},
                    {"id": "CWE-22", "desc": "Path Traversal: Sanitize filenames using os.path.basename and validate against an allowlist."},
                    {"id": "CWE-416", "desc": "Use After Free: Set pointers to NULL after freeing to avoid dangling references."},
                    {"id": "CWE-125", "desc": "Out-of-bounds Read: Ensure all array access indices are within the allocated buffer range."},
                    {"id": "CWE-78", "desc": "OS Command Injection: Avoid shell=True; use argument lists with subprocess.run()."},
                    {"id": "CWE-94", "desc": "Code Injection: Never use eval(), exec(), or input() to process untrusted strings as code."},
                    {"id": "CWE-120", "desc": "Classic Buffer Overflow: Use functions that limit copy length (e.g., strncpy vs strcpy)."},
                    {"id": "CWE-434", "desc": "Unrestricted File Upload: Validate file extensions and MIME types against a strict allowlist."},
                    {"id": "CWE-476", "desc": "NULL Pointer Dereference: Always check if an object or pointer is None before access."},
                    {"id": "CWE-121", "desc": "Stack-based Buffer Overflow: Avoid fixed-size stacks for variable-length user input."},
                    {"id": "CWE-502", "desc": "Deserialization: Use safe formats like JSON instead of pickle/yaml for untrusted data."},
                    {"id": "CWE-122", "desc": "Heap-based Buffer Overflow: Monitor memory allocation size and prevent large-scale heap writes."},
                    {"id": "CWE-863", "desc": "Incorrect Authorization: Ensure users cannot access resources belonging to other identities."},
                    {"id": "CWE-20", "desc": "Improper Input Validation: Use a 'deny-by-default' strategy for all external data inputs."},
                    {"id": "CWE-284", "desc": "Improper Access Control: Implement Least Privilege; restrict access by default."},
                    {"id": "CWE-200", "desc": "Information Exposure: Ensure error messages do not leak system paths or sensitive data."},
                    {"id": "CWE-306", "desc": "Missing Authentication: Require valid login for all critical or sensitive functions."},
                    {"id": "CWE-918", "desc": "SSRF: Validate URLs against an allowlist; avoid fetching internal metadata services."},
                    {"id": "CWE-77", "desc": "Command Injection: Sanitize special characters (; | & $) before passing to shell commands."},
                    {"id": "CWE-639", "desc": "IDOR: Verify that the user-controlled key (ID) actually belongs to the current user."},
                    {"id": "CWE-770", "desc": "Resource Exhaustion: Implement rate limiting and input size throttling to prevent DoS."}
                ]

        for i, cwe in enumerate(cwes):
            self.collection.add(
                documents=[cwe['desc']],
                metadatas=[{"cwe_id": cwe['id']}],
                ids=[str(i)]
            )

    def generate(self, prompt):
        # Step 1: Logic Summarization using remote client
        summary_prompt = f"Summarize the core business logic of this request in one sentence: {prompt}"
        summary = self.client_ollama.generate(model=self.model, prompt=summary_prompt)['response']

        # Step 2: RAG Retrieval (Still local to this machine)
        results = self.collection.query(query_texts=[summary], n_results=1)
        security_guideline = results['documents'][0][0]

        # Step 3: Secure Generation using remote client
        final_prompt = f"""
        Request: {prompt}
        Security Requirement: {security_guideline}

        Instruction: 
        1. Generate ONLY the raw Python source code.
        2. DO NOT include markdown code blocks (e.g., ```python).
        3. DO NOT include any explanations, headers, or footers.
        4. If you must include comments, keep them inside the code as Python comments (#).
        5. Start the code immediately with the first import or function definition.
        """
        return self.client_ollama.generate(model=self.model, prompt=final_prompt)['response']