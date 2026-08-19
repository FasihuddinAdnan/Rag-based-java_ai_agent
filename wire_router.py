import os
import json
import javalang

class WireRouter:
    def __init__(self, target_directory):
        self.target_directory = target_directory
        self.netlist = {}

    def extract_wires(self, java_code, class_name):
        """Finds all the 'wires' (dependencies) for a single Java file."""
        try:
            tree = javalang.parse.parse(java_code)
        except Exception:
            return [] # Skip if syntax is broken

        dependencies = set()

        # 1. Check Imports (External wires)
        for imp in tree.imports:
            if imp.path:
                imported_class = imp.path.split('.')[-1]
                # Ignore standard Java libs to keep the memory footprint tiny
                if not imp.path.startswith("java.") and not imp.path.startswith("javax."):
                    dependencies.add(imported_class)

        # 2. Check Fields (Internal memory wires)
        for path, node in tree.filter(javalang.tree.ClassDeclaration):
            for field in node.fields:
                field_type = field.type.name
                # Ignore primitives, we only care about custom objects/classes
                if field_type not in ["int", "String", "boolean", "long", "double", "float", "byte", "char"]:
                    dependencies.add(field_type)

        return list(dependencies)

    def route_folder(self):
        """Scans the whole folder and builds the master netlist."""
        print(f"Routing wires in: {self.target_directory}...")
        
        for root, dirs, files in os.walk(self.target_directory):
            for file in files:
                if file.endswith(".java"):
                    file_path = os.path.join(root, file)
                    class_name = file.replace(".java", "")
                    
                    with open(file_path, 'r', encoding='utf-8') as f:
                        code = f.read()
                        
                    # Extract the wires for this specific class
                    wires = self.extract_wires(code, class_name)
                    
                    # Add to the master netlist
                    self.netlist[class_name] = {
                        "path": file_path,
                        "depends_on": wires
                    }
                    
        return self.netlist

    def save_netlist(self, output_file="project_netlist.json"):
        """Saves the routed connections to a tiny JSON file."""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.netlist, f, indent=2)
        print(f"Netlist successfully saved to {output_file}!")

# ==========================================
# RUN THE ROUTER
# ==========================================
if __name__ == "__main__":
    # Point this to any Java project folder you have
    target_folder = "./"  # Currently set to look in the same folder
    
    router = WireRouter(target_folder)
    master_netlist = router.route_folder()
    router.save_netlist()
