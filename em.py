
import itertools
import sys


class GraphNode:

    def __init__(self, name, nvalues, values):
        self.node_name = name
        self.children = []
        self.parents = []
        self.nvalues = nvalues
        self.values = values
        self.cpt = []
        self._value_index = {val: idx for idx, val in enumerate(values)}

        self._parent_indices = None
        self._parent_radices = None
        self._parent_multipliers = None
        self._parent_combos = None

    def get_name(self):
        return self.node_name

    def get_children(self):
        return self.children

    def get_parents(self):
        return self.parents

    def get_cpt(self):
        return self.cpt

    def get_nvalues(self):
        return self.nvalues

    def get_values(self):
        return self.values

    def get_value_index(self, value):
        return self._value_index.get(value, -1)

    def set_cpt(self, new_cpt):
        self.cpt = list(new_cpt)

    def set_parents(self, parent_nodes):
        self.parents = list(parent_nodes)

    def add_child(self, new_child_index):
        if new_child_index not in self.children:
            self.children.append(new_child_index)
            return 1
        return 0

    def precompute_parent_structures(self, bayes_net, name_to_index):
        if not self.parents:
            self._parent_indices = []
            self._parent_radices = []
            self._parent_multipliers = []
            self._parent_combos = None
            return

        parent_indices = [name_to_index[pname] for pname in self.parents]
        parent_nodes = [bayes_net.nodes[idx] for idx in parent_indices]
        radices = [pnode.get_nvalues() for pnode in parent_nodes]

        multipliers = [1] * len(radices)
        if len(radices) > 0:
            prod = 1
            for i in range(len(radices) - 1, -1, -1):
                multipliers[i] = prod
                prod *= radices[i]

       
        parent_value_lists = [pnode.get_values() for pnode in parent_nodes]
        
        parent_value_index_lists = [
            [pnode.get_value_index(v) for v in pnode.get_values()] for pnode in parent_nodes
        ]
        all_combos = None
        if parent_value_index_lists:
            all_combos = list(itertools.product(*parent_value_index_lists))

        self._parent_indices = parent_indices
        self._parent_radices = radices
        self._parent_multipliers = multipliers
        self._parent_combos = all_combos


class Network:

    def __init__(self):
        self.nodes = []
        self._node_cache = {}

    def add_node(self, node):
        self.nodes.append(node)
        self._node_cache[node.get_name()] = node
        return 0

    def get_node(self, i):
        if 0 <= i < len(self.nodes):
            return self.nodes[i]
        return None

    def net_size(self):
        return len(self.nodes)

    def get_index(self, val_name):
        for i, node in enumerate(self.nodes):
            if node.get_name() == val_name:
                return i
        return -1

    def get_nth_node(self, n):
        if 0 <= n < len(self.nodes):
            return self.nodes[n]
        return None

    def search_node(self, val_name):
        return self._node_cache.get(val_name, None)


def cpt_get_probability_int(node, node_value_index, record_ints):
    if node._parent_indices is None or len(node._parent_indices) == 0:
        cpt = node.get_cpt()
        if node_value_index < 0 or node_value_index >= len(cpt):
            return 0.0
        return cpt[node_value_index]

    row = 0
    for p_idx, mult in zip(node._parent_indices, node._parent_multipliers):
        pv = record_ints[p_idx]
        if pv < 0:
            return 0.0
        row += pv * mult

    final_index = row * node.get_nvalues() + node_value_index
    cpt = node.get_cpt()
    if final_index < 0 or final_index >= len(cpt):
        return 0.0
    return cpt[final_index]


def calculate_joint_probability_int(bayes_net, record_ints):
    prob = 1.0
    for node_idx, node in enumerate(bayes_net.nodes):
        val_idx = record_ints[node_idx]
        
        if val_idx < 0:
            continue
        p = cpt_get_probability_int(node, val_idx, record_ints)
        prob *= p
        if prob == 0.0:
            return 0.0
    return prob


def convert_raw_data_to_indexed(bayes_net, raw_data):
    name_to_index = {node.get_name(): i for i, node in enumerate(bayes_net.nodes)}
    indexed_data = []
    for dp in raw_data:
        record = dp['record']
        weight = dp.get('weight', 1.0)
        values = [-1] * bayes_net.net_size()
        missing_positions = []
        for name, val in record.items():
            if name not in name_to_index:
                raise ValueError(f"Unknown variable {name} in data.")
            idx = name_to_index[name]
            if val is None:
                values[idx] = -1
                missing_positions.append(idx)
            else:
                node = bayes_net.get_nth_node(idx)
                vidx = node.get_value_index(val)
                if vidx == -1:
                    raise ValueError(f"Unknown value '{val}' for variable '{name}'")
                values[idx] = vidx
        indexed_data.append({'values': values, 'weight': weight, 'missing_positions': missing_positions})
    return indexed_data


def init_cpts_from_data_indexed(bayes_net, indexed_data):
    complete_records = []
    for dp in indexed_data:
        if not dp['missing_positions']:
            complete_records.append(dp)

    total_weight = sum(dp['weight'] for dp in complete_records)

    name_to_index = {node.get_name(): i for i, node in enumerate(bayes_net.nodes)}
    for node in bayes_net.nodes:
        node.precompute_parent_structures(bayes_net, name_to_index)

    for node_idx, node in enumerate(bayes_net.nodes):
        nvals = node.get_nvalues()
        parents = node._parent_indices
        if not parents:
            counts = [1.0 for i in range(nvals)]
            for rec in complete_records:
                w = rec['weight']
                val = rec['values'][node_idx]
                if val >= 0:
                    counts[val] += w
            s = sum(counts)
            cpt = [0]*len(counts)
            for i in range(len(counts)):

                cpt[i] = counts[i]/s 
            node.set_cpt(cpt)
        else:
            combos = node._parent_combos
            if combos is None:
                combos = [()]
            cpt = []
            for prow in combos:
                counts = [1.0] * nvals
                for rec in complete_records:
                    w = rec['weight']
                    vals = rec['values']
                    obsvals=[]
                    for pnode_index in node._parent_indices:
                        obsvals.append(vals[pnode_index])
                    if tuple(obsvals)==prow:
                        child_val = vals[node_idx]
                        if child_val >= 0:
                            counts[child_val] += w
                s = sum(counts)
                if s == 0:
                    probs = [1.0 / nvals] * nvals
                else:
                    probs = [c / s for c in counts]
                cpt.extend(probs)
            node.set_cpt(cpt)


def expectation_step_indexed(bayes_net, indexed_data):
    Nnodes = bayes_net.net_size()
    weighted = []
    nodes = bayes_net.nodes
    pattern_cache = {}
    for dp in indexed_data:
        if 'missing_positions' not in dp:
            dp['missing_positions'] = [i for i, val in enumerate(dp['values']) if val == '?']


        
        vals = dp['values'][:]
        weight = dp['weight']
        missing = dp['missing_positions']
        if len(missing)==0:
            weighted.append({'values': vals, 'weight': weight})
            continue
        tup = tuple(missing)
        if tup not in pattern_cache.keys():
            lists=[]
            for pos in missing:
                lists.append(list(range(nodes[pos].get_nvalues())))
            pattern_cache[tup] = lists
        lists = pattern_cache[tup]

        combinations = []
        for combo in itertools.product(*lists):
            for pos in missing:
                i = missing.index(pos)
                vals[pos] = combo[i]
                
            pr = calculate_joint_probability_int(bayes_net,vals)
            combinations.append((combo,pr))
        norm=0
        for comb in combinations:
            norm +=comb[1]
        
        for comb in combinations:
            new_vals = vals[:]
            for (i,pos) in enumerate(missing):
                new_vals[pos] = comb[0][i]
            weighted.append({'values': new_vals, 'weight': comb[1]/norm})
             
        
            

    return weighted


def maximization_step_indexed(bayes_net, weighted_data):
    N = len(weighted_data)
    nodes = bayes_net.nodes

    old_cpts = [list(node.get_cpt()) for node in nodes]
    values_list = [rec['values'] for rec in weighted_data]
    weights_list = [rec['weight'] for rec in weighted_data]
    for node_idx, node in enumerate(nodes):
        nvals = node.nvalues
        npars = node._parent_indices
        if len(npars)==0:
            counts = [1.0 for i in range(nvals)]
            for record in range(len(values_list)):
                vals = values_list[record][node_idx]
                weight = weights_list[record]
                if vals > -1:
                    counts[vals] += weight
            s = sum(counts)
            cpt = []
            for c in counts:
                cpt.append(c/s)
            node.set_cpt(cpt)


        else:
            counts_prow = dict()
            pmultipliers = node._parent_multipliers
            for prow in range(len(node._parent_combos)):
                counts_prow[prow] = [1.0] * nvals
            
            for record in range(len(values_list)):
                prow = 0
                for ppos, pind in enumerate(npars):
                    multiplier = pmultipliers[ppos]
                    value = values_list[record][pind]
                    prow += value*multiplier
                if prow not in counts_prow.keys():
                    counts_prow[prow] = [1.0]*nvals
                
                w = weights_list[record]

                child_value = values_list[record][node_idx]
                if child_value>=0:
                    counts_prow[prow][child_value] += w
            combos = node._parent_combos 
            if combos is None:
                combos = [()]

            cpt = []
            for combo in combos:
                
                prow = 0
                for i_p, v in enumerate(combo):
                    prow += v * pmultipliers[i_p]
                counts = counts_prow.get(prow)
                s = sum(counts)
                if s == 0:
                    probs = [1.0 / nvals] * nvals
                else:
                    probs = [c/s for c in counts]
                cpt.extend(probs)
            node.set_cpt(cpt)

    total_diff = 0.0
    total_params = 0
    for old, node in zip(old_cpts, nodes):
        new = node.get_cpt()
        m = min(len(old), len(new))
        for i in range(m):
            total_diff += abs(old[i] - new[i])
            total_params += 1
        if len(old) > m:
            for i in range(m, len(old)):
                total_diff += abs(old[i])
                total_params += 1
        if len(new) > m:
            for i in range(m, len(new)):
                total_diff += abs(new[i])
                total_params += 1

    if total_params == 0:
        return 0.0
    return total_diff / total_params


def em_algorithm(bayes_net, raw_data, threshold=0.01, max_iterations=100):
    indexed_data = convert_raw_data_to_indexed(bayes_net, raw_data)
    init_cpts_from_data_indexed(bayes_net, indexed_data)
    
    iteration = 0
    converged = False
    
    while iteration < max_iterations and not converged:
        weighted = expectation_step_indexed(bayes_net, indexed_data)
        diff = maximization_step_indexed(bayes_net, weighted)
        
        if diff < threshold:
            converged = True
        
        iteration += 1

    return iteration


def read_data_file(filename, bayes_net):
    data = []

    var_names = [node.get_name() for node in bayes_net.nodes]

    try:
        with open(filename, 'r') as file:
            for line_num, line in enumerate(file, 1):
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                values = []
                parts = line.split(',')
                for part in parts:
                    part = part.strip()
                    if part.startswith('"') and part.endswith('"'):
                        part = part[1:-1]
                    elif part.startswith("'") and part.endswith("'"):
                        part = part[1:-1]
                    values.append(part)

                if len(values) != len(var_names):
                    continue

                record = {}
                for var_name, value in zip(var_names, values):
                    if value == "?":
                        record[var_name] = None
                    else:
                        record[var_name] = value

                data.append({
                    'record': record,
                    'weight': 1.0
                })

    except FileNotFoundError:
        return []

    return data


def create_simple_test_network():
    net = Network()

    node_a = GraphNode("A", 2, ["true", "false"])
    node_b = GraphNode("B", 2, ["true", "false"])
    node_c = GraphNode("C", 2, ["true", "false"])

    net.add_node(node_a)
    net.add_node(node_b)
    net.add_node(node_c)

    node_b.set_parents(["A"])
    node_a.add_child(1)

    node_c.set_parents(["B"])
    node_b.add_child(2)

    node_a.set_cpt([0.5, 0.5])
    node_b.set_cpt([0.5, 0.5, 0.5, 0.5])
    node_c.set_cpt([0.5, 0.5, 0.5, 0.5])

    return net


def read_network(filename):
    bayes_net = Network()

    try:
        with open(filename, 'r') as file:
            lines = file.readlines()
    except FileNotFoundError:
        return bayes_net

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if not line or line.startswith('#'):
            i += 1
            continue

        tokens = line.split()

        if tokens and tokens[0] == 'variable':
            var_name = tokens[1]

            i += 1
            if i < len(lines):
                line = lines[i].strip()

                parts = line.split('[')
                if len(parts) > 1:
                    try:
                        num_values = int(parts[1].split(']')[0].strip())
                    except Exception:
                        num_values = None

                    values_part = line.split('{')[1].split('}')[0]
                    values = []
                    for v in values_part.split():
                        v = v.strip().rstrip(',')
                        if v.startswith('"') and v.endswith('"'):
                            v = v[1:-1]
                        elif v.startswith("'") and v.endswith("'"):
                            v = v[1:-1]
                        if v:
                            values.append(v)

                    if num_values is None:
                        num_values = len(values)

                    new_node = GraphNode(var_name, num_values, values)
                    bayes_net.add_node(new_node)

        elif tokens and tokens[0] == 'probability':
            full_prob_line = line
            while '{' not in full_prob_line and i < len(lines) - 1:
                i += 1
                full_prob_line += ' ' + lines[i].strip()

            start_paren = full_prob_line.find('(')
            end_paren = full_prob_line.find(')')
            pipe_pos = full_prob_line.find('|')

            if start_paren != -1 and end_paren != -1:
                prob_content = full_prob_line[start_paren + 1:end_paren]

                if pipe_pos != -1 and pipe_pos < end_paren:
                    node_name = prob_content[:pipe_pos - start_paren - 1].strip()
                    parents_str = prob_content[pipe_pos - start_paren:].strip()
                    parents = [p.strip().rstrip(',') for p in parents_str.split() if p.strip()]
                else:
                    node_name = prob_content.strip()
                    parents = []

                node = bayes_net.search_node(node_name)
                index = bayes_net.get_index(node_name)

                if node:
                    for parent in parents:
                        parent_node = bayes_net.search_node(parent)
                        if parent_node:
                            parent_node.add_child(index)

                    node.set_parents(parents)

                    cpt = []
                    i += 1
                    while i < len(lines):
                        line = lines[i].strip()
                        if line == '};':
                            break
                        if not line:
                            i += 1
                            continue

                        close_paren = line.find(')')
                        if close_paren != -1:
                            prob_part = line[close_paren + 1:]
                        elif 'table' in line:
                            table_pos = line.find('table')
                            prob_part = line[table_pos + 5:]
                        else:
                            prob_part = line

                        tokens = prob_part.replace(',', ' ').replace(';', ' ').split()
                        for token in tokens:
                            try:
                                cpt.append(float(token))
                            except ValueError:
                                pass

                        i += 1

                    if cpt and not all(x == -1 for x in cpt):
                        node.set_cpt(cpt)

        i += 1

    return bayes_net


def write_network(filename, bayes_net):
    try:
        with open(filename, 'w') as outfile:
            outfile.write("// Bayesian Network\n\n")

            N = bayes_net.net_size()

            for i in range(N):
                node = bayes_net.get_nth_node(i)
                outfile.write(f"variable {node.get_name()} {{\n")
                outfile.write(f"  type discrete [ {node.get_nvalues()} ] = {{ ")

                vals = node.get_values()
                outfile.write(", ".join(vals))
                outfile.write(" };\n")
                outfile.write("}\n")

            for i in range(N):
                node = bayes_net.get_nth_node(i)
                parents = node.get_parents()
                values = node.get_values()
                cpt = node.get_cpt()

                outfile.write(f"probability ( {node.get_name()}")
                if parents:
                    outfile.write(" | ")
                    outfile.write(", ".join(parents))
                outfile.write(" ) {\n")

                radices = []
                for pname in parents:
                    pnode = bayes_net.search_node(pname)
                    radices.append(pnode.get_nvalues())

                parent_combinations = 1
                for r in radices:
                    parent_combinations *= r

                cpt_index = 0

                if not parents:
                    outfile.write("    table ")
                    probs = []
                    for k in range(len(values)):
                        if cpt_index < len(cpt):
                            probs.append(f"{cpt[cpt_index]:.6f}")
                            cpt_index += 1
                        else:
                            probs.append("-1")
                    outfile.write(", ".join(probs))
                    outfile.write(";\n")
                else:
                    for comb in range(parent_combinations):
                        idx = [0] * len(parents)
                        tmp = comb
                        for p in range(len(parents) - 1, -1, -1):
                            idx[p] = tmp % radices[p]
                            tmp //= radices[p]

                        outfile.write("    ( ")
                        parent_vals = []
                        for p in range(len(parents)):
                            pnode = bayes_net.search_node(parents[p])
                            pvals = pnode.get_values()
                            parent_vals.append(pvals[idx[p]])
                        outfile.write(", ".join(parent_vals))
                        outfile.write(" ) ")

                        probs = []
                        for k in range(len(values)):
                            if cpt_index < len(cpt):
                                probs.append(f"{cpt[cpt_index]:.6f}")
                                cpt_index += 1
                            else:
                                probs.append("-1")
                        outfile.write(", ".join(probs))
                        outfile.write(";\n")

                outfile.write("};\n\n")

    except IOError:
        pass


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(1)

    network_file = sys.argv[1]
    data_file = sys.argv[2]

    bayes_net = read_network(network_file)

    if bayes_net.net_size() == 0:
        sys.exit(1)

    raw_data = read_data_file(data_file, bayes_net)

    if not raw_data:
        sys.exit(1)

    num_iterations = em_algorithm(bayes_net, raw_data, threshold=0.001, max_iterations=100)

    output_file = "solved_hailfinder.bif"
    write_network(output_file, bayes_net)