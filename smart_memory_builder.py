import os
import json
import sys
from pathlib import Path

# Import your two engine modules
try:
    from folder_analyzer import compress_java_to_skeleton
    from wire_router import WireRouter
except ImportError:
    print("[ERROR] Ensure folder_analyzer.py and wire_router.py are in the same folder!")
    sys.exit(1)


class SmartMemoryBuilder:
    def __init__(self, target_directory):
        self.target_dir = Path(target_directory).resolve()
        self.router = WireRouter(str(self.target_dir))
        self.raw_total_bytes = 0

    def build(self, output_json="smart_memory.json", output_txt="smart_memory.txt"):
        print("=" * 70)
        print(f"  SYNTHESIZING SMART MEMORY FOR: {self.target_dir.name}")
        print("=" * 70)

        # 1. Step 1: Run WireRouter to get the Connectivity Graph (Netlist)
        print("\n[1/3] Routing Wires (Extracting Dependencies)...")
        wire_graph = self.router.route_folder()

        master_memory = {
            "meta": {
                "project_name": self.target_dir.name,
                "total_components": len(wire_graph),
            },
            "components": {}
        }

        # 2. Step 2: Extract Skeletons (Components) & Merge
        print("\n[2/3] Extracting Skeletons (Parsing AST Components)...")
        for class_name, info in wire_graph.items():
            file_path = info["path"]
            
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    code = f.read()
                    self.raw_total_bytes += len(code.encode("utf-8"))

                # Extract AST skeleton
                skeleton = compress_java_to_skeleton(code)

                # Fuse Wire data + Component Skeleton into unified node
                master_memory["components"][class_name] = {
                    "file_path": os.path.relpath(file_path, self.target_dir),
                    "depends_on": info["depends_on"],
                    "skeleton": skeleton
                }
            except Exception as e:
                print(f"  -> Warning: Could not process {class_name}: {e}")

        # 3. Step 3: Save JSON & Prompt-Ready Text Block
        print("\n[3/3] Writing Smart Memory Artifacts...")
        
        # Output 1: Structured JSON Netlist
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(master_memory, f, indent=2)

        # Output 2: Ultra-dense Text Block (Formatted specifically for LLM Prompts)
        prompt_text = self._generate_llm_prompt_block(master_memory)
        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(prompt_text)

        # 4. Calculate Compression Statistics
        compressed_bytes = len(prompt_text.encode("utf-8"))
        raw_mb = self.raw_total_bytes / (1024 * 1024)
        compressed_kb = compressed_bytes / 1024
        
        reduction = 100 * (1 - (compressed_bytes / max(1, self.raw_total_bytes)))

        print("\n" + "=" * 70)
        print("  SMART MEMORY SYNTHESIS COMPLETE!")
        print("=" * 70)
        print(f"  -> Total Java Classes:   {len(master_memory['components'])}")
        print(f"  -> Original Code Size:  {raw_mb:.2f} MB")
        print(f"  -> Smart Memory Size:   {compressed_kb:.2f} KB")
        print(f"  -> Compression Ratio:   {reduction:.1f}% reduction")
        print(f"  -> Output JSON:         {output_json}")
        print(f"  -> Output LLM Context:  {output_txt}")
        print("=" * 70)

    def _generate_llm_prompt_block(self, memory):
        """Formats the JSON netlist into a dense, token-efficient string for LLM context."""
        out = [f"=== PROJECT ARCHITECTURE BLUEPRINT: {memory['meta']['project_name']} ===\n"]
        
        for name, data in memory["components"].items():
            deps = ", ".join(data["depends_on"]) if data["depends_on"] else "None"
            out.append(f"--- [COMPONENT: {name}] ---")
            out.append(f"File: {data['file_path']}")
            out.append(f"Wires/Dependencies: [{deps}]")
            out.append("Skeleton:")
            out.append(data["skeleton"])
            out.append("")  # Blank line separator
            
        return "\n".join(out)


# ==========================================
# CLI DRIVER
# ==========================================
if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "./"
    builder = SmartMemoryBuilder(target)
    builder.build()
