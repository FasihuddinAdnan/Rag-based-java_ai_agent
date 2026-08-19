import javalang

def compress_java_to_skeleton(java_code):
    """
    Parses Java code and extracts ONLY the class names, 
    variables, and method signatures. 
    """
    try:
        # This builds the Abstract Syntax Tree (AST)
        tree = javalang.parse.parse(java_code)
    except javalang.parser.JavaSyntaxError:
        return "// ERROR: Could not parse Java file due to syntax errors."

    skeleton = ""

    # Find every class in the file
    for path, node in tree.filter(javalang.tree.ClassDeclaration):
        skeleton += f"class {node.name} {{\n"
        
        # 1. Extract class-level variables (Fields)
        for field in node.fields:
            field_type = field.type.name
            for decl in field.declarators:
                skeleton += f"    {field_type} {decl.name};\n"
                
        # 2. Extract method signatures (ignoring the body logic)
        for method in node.methods:
            # Handle return types (Constructors return nothing, so they are None)
            ret_type = method.return_type.name if method.return_type else "void"
            
            # Extract parameters like (String id, int count)
            params = ", ".join([f"{p.type.name} {p.name}" for p in method.parameters])
            
            skeleton += f"    {ret_type} {method.name}({params});\n"
            
        skeleton += "}\n\n"
        
    return skeleton.strip()

# ==========================================
# TEST THE COMPRESSION
# ==========================================
if __name__ == "__main__":
    # Imagine this is a 500-line, 50KB Java file filled with complex database logic
    heavy_java_file = """
    public class UserService {
        private DatabaseConnection dbRepo;
        private int maxUsers;

        public User getUserById(String id) {
            // 100 lines of complex database querying here
            // Cache checking, security validation...
            return dbRepo.findById(id);
        }

        public void deleteUser(String id, boolean force) {
            // 200 lines of cascade deletion logic...
            dbRepo.delete(id, force);
        }
    }
    """

    print("--- COMPRESSED SMART MEMORY SKELETON ---")
    compressed_memory = compress_java_to_skeleton(heavy_java_file)
    print(compressed_memory)
