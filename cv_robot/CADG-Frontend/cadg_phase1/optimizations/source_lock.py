import ast, hashlib, inspect, json, textwrap

def signature(tree):

    def canonical(node):
        if isinstance(node, ast.AST):
            return [type(node).__name__, [[key, canonical(value)] for (key, value) in ast.iter_fields(node) if not (key == 'type_params' and value == [])]]
        if isinstance(node, list):
            return [canonical(x) for x in node]
        return node
    value = json.dumps(canonical(tree), separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(value.encode()).hexdigest()

def source_tree(function):
    if function.__closure__:
        raise RuntimeError('Closure recompilation forbidden: ' + function.__qualname__)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RuntimeError('Expected exactly one function')
    tree.body[0].decorator_list = []
    return tree
