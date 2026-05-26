import networkx as nx
import itertools
import random
from collections import deque
import time
import numpy as np


def generate_hypercube(n):
    """
    生成超立方体Qn
    """
    # 节点数为2^n，每个节点用二进制串表示
    num_nodes = 2 ** n
    G = nx.Graph()

    # 添加节点
    for i in range(num_nodes):
        G.add_node(i)

    # 添加边：两个节点之间如果二进制表示只有一位不同，则添加边
    for i in range(num_nodes):
        for bit in range(n):
            # 翻转第bit位
            neighbor = i ^ (1 << bit)
            if neighbor > i:  # 避免重复添加边
                G.add_edge(i, neighbor)

    return G


def is_h_extra_r_component_cut(graph, fault_set, h, r):
    """
    检查故障点集S是否是h-extra-r-component点割
    条件：
    1. G-S不连通
    2. G-S至少有r个连通分量
    3. 每个连通分量至少包含h+1个节点
    """
    # 创建副本并移除故障节点
    temp_graph = graph.copy()
    temp_graph.remove_nodes_from(fault_set)

    # 检查连通分量
    components = list(nx.connected_components(temp_graph))

    # 条件1: G-S不连通
    if len(components) < 2:
        return False

    # 条件2: 至少有r个连通分量
    if len(components) < r:
        return False

    # 条件3: 每个连通分量至少包含h+1个节点
    for component in components:
        if len(component) < h + 1:
            return False

    return True


def find_h_extra_r_component_cut(graph, num_faults, h, r, max_attempts=100):
    """
    寻找满足h-extra-r-component点割条件的故障节点集合
    """
    nodes = list(graph.nodes())

    for attempt in range(max_attempts):
        # 随机选择故障节点
        fault_set = set(random.sample(nodes, num_faults))

        # 检查是否满足条件
        if is_h_extra_r_component_cut(graph, fault_set, h, r):
            return fault_set

    # 如果找不到符合条件的故障集，返回None
    return None


def initialize_fault_set_with_condition(graph, num_faults, h, r, verbose=False):
    """
    初始化满足h-extra-r-component点割条件的故障节点集合
    """
    if verbose:
        print(f"正在寻找满足h={h}, r={r}条件的故障节点集合...")

    fault_set = find_h_extra_r_component_cut(graph, num_faults, h, r)

    if fault_set is None:
        if verbose:
            print(f"警告: 无法找到满足h={h}, r={r}条件的故障节点集合，使用随机故障集")
        # 回退到随机选择
        nodes = list(graph.nodes())
        fault_set = set(random.sample(nodes, num_faults))
    else:
        if verbose:
            print(f"成功找到满足条件的故障节点集合，包含 {len(fault_set)} 个节点")

    return fault_set


def pmc_test(tester, testee, fault_set):
    """
    根据PMC模型进行单次测试
    tester: 测试节点
    testee: 被测试节点
    fault_set: 故障节点集合
    """
    # 如果tester是故障节点，结果随机
    if tester in fault_set:
        return random.choice([0, 1])

    # 如果tester是无故障节点
    if testee in fault_set:
        return 1  # 检测到故障
    else:
        return 0  # 无故障


def has_all_faulty_neighbors(node, fault_set, graph):
    """
    检查一个节点的所有邻居是否都是故障节点
    """
    neighbors = list(graph.neighbors(node))
    if not neighbors:  # 如果没有邻居
        return False

    return all(neighbor in fault_set for neighbor in neighbors)


def initialize_fault_set(graph, num_faults):
    """
    初始化故障节点集合，允许出现"所有邻居都是故障节点"的情况
    """
    nodes = list(graph.nodes())

    # 简单随机选择故障节点，不添加任何约束
    fault_set = set(random.sample(nodes, num_faults))

    return fault_set


def build_test_matrix(graph, fault_set):
    """
    构建测试矩阵，|V|×|V|大小，如果节点i和j相邻，则进行测试
    """
    nodes = list(graph.nodes())
    n = len(nodes)

    # 创建节点到索引的映射
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    # 初始化测试矩阵，-1表示未测试（不相邻）
    test_matrix = np.full((n, n), -1, dtype=int)

    # 填充测试矩阵
    for i, node_i in enumerate(nodes):
        neighbors = list(graph.neighbors(node_i))
        for neighbor in neighbors:
            j = node_to_idx[neighbor]

            # 使用PMC模型进行测试
            test_result = pmc_test(node_i, neighbor, fault_set)
            test_matrix[i][j] = test_result

    return test_matrix, nodes, node_to_idx


def new_pmc_diagnosis_algorithm(graph, fault_set, verbose=False):
    """
    新的PMC模型故障诊断算法（基于测试矩阵）
    """
    # 构建测试矩阵
    test_matrix, nodes, node_to_idx = build_test_matrix(graph, fault_set)
    n = len(nodes)

    # 初始化集合
    fault_free_set = set()  # 无故障集合
    fault_set_diagnosed = set()  # 诊断出的故障集合
    fault_free_queue = deque()  # 无故障队列
    fault_queue = deque()  # 故障队列
    visited = set()  # 已访问节点

    # 步骤1: 统计每个节点的被测试得分（列和）
    node_scores = []
    for j, node in enumerate(nodes):
        # 只考虑相邻节点的测试（即测试矩阵中不为-1的值）
        column_sum = 0
        count = 0
        for i in range(n):
            if test_matrix[i][j] != -1:  # 只考虑有效的测试
                column_sum += test_matrix[i][j]
                count += 1

        # 计算平均得分（如果被测试过）
        avg_score = column_sum / max(count, 1)
        node_scores.append((node, avg_score, column_sum))

    # 按得分从小到大排序（得分越低，越可能是无故障节点）
    node_scores.sort(key=lambda x: x[1])

    if verbose:
        print(f"节点得分排序（前20个）:")
        for i in range(min(20, len(node_scores))):
            node, avg_score, total_score = node_scores[i]
            print(f"  节点 {node}:  总得分={total_score}")

    # 步骤2: 选择得分最小的节点作为第一个无故障节点
    first_node, first_score, _ = node_scores[0]
    fault_free_set.add(first_node)
    fault_free_queue.append(first_node)
    visited.add(first_node)

    if verbose:
        print(f"选择得分最小的节点 {first_node} (得分={first_score:.3f}) 作为第一个无故障节点")

    # 步骤3: 处理无故障队列
    while fault_free_queue:
        current = fault_free_queue.popleft()
        current_idx = node_to_idx[current]

        # 查看当前节点测试其邻居的结果
        for neighbor in graph.neighbors(current):
            if neighbor in visited:
                continue

            neighbor_idx = node_to_idx[neighbor]
            test_result = test_matrix[current_idx][neighbor_idx]

            if test_result == 0:
                # 邻居无故障
                fault_free_set.add(neighbor)
                fault_free_queue.append(neighbor)
                visited.add(neighbor)
                if verbose:
                    print(f"诊断: 节点 {neighbor} 无故障 (由无故障节点 {current} 测试，结果={test_result})")
            elif test_result == 1:
                # 邻居有故障
                fault_set_diagnosed.add(neighbor)
                fault_queue.append(neighbor)
                visited.add(neighbor)
                if verbose:
                    print(f"诊断: 节点 {neighbor} 有故障 (由无故障节点 {current} 测试，结果={test_result})")

    # 步骤4: 处理故障队列
    while fault_queue:
        current = fault_queue.popleft()
        current_idx = node_to_idx[current]

        # 查看邻居测试当前节点的结果
        for neighbor in graph.neighbors(current):
            if neighbor in visited:
                continue

            neighbor_idx = node_to_idx[neighbor]
            test_result = test_matrix[neighbor_idx][current_idx]

            if test_result == 0:
                # 邻居测试当前节点为无故障，邻居可能也是故障
                fault_set_diagnosed.add(neighbor)
                fault_queue.append(neighbor)
                visited.add(neighbor)
                if verbose:
                    print(f"诊断: 节点 {neighbor} 有故障 (因{neighbor}测试故障节点{current}结果为0)")

    # 步骤5: 处理剩余未访问节点
    all_nodes = set(nodes)
    remaining_nodes = all_nodes - visited

    if remaining_nodes:
        # 将剩余节点加入故障集合
        fault_set_diagnosed.update(remaining_nodes)
        if verbose:
            print(f"将剩余 {len(remaining_nodes)} 个未访问节点加入故障集合")

    # 计算无故障集合（所有不在故障集合中的节点）
    diagnosed_fault_free_set = all_nodes - fault_set_diagnosed

    if verbose:
        print(f"\n诊断完成:")
        print(f"  无故障节点数: {len(diagnosed_fault_free_set)}")
        print(f"  故障节点数: {len(fault_set_diagnosed)}")
        print(f"  未访问节点数: {len(remaining_nodes)}")

    return diagnosed_fault_free_set, fault_set_diagnosed


def evaluate_diagnosis_with_details(true_fault_set, diagnosed_fault_set, diagnosed_fault_free_set, all_nodes, graph,
                                    trial_num=0):
    """
    评估诊断结果的准确性，并显示详细对比
    """
    true_fault_free_set = set(all_nodes) - true_fault_set

    # 计算真正例、假正例等
    true_positive = len(diagnosed_fault_set & true_fault_set)
    false_positive = len(diagnosed_fault_set - true_fault_set)
    true_negative = len(diagnosed_fault_free_set & true_fault_free_set)
    false_negative = len(diagnosed_fault_free_set - true_fault_free_set)

    accuracy = (true_positive + true_negative) / len(all_nodes) if len(all_nodes) > 0 else 0
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
    recall = true_positive / len(true_fault_set) if len(true_fault_set) > 0 else 1

    # 新增FPR计算
    fpr = false_positive / (false_positive + true_negative) if (false_positive + true_negative) > 0 else 0

    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    # TNR（真负率）指标
    tnr = true_negative / len(true_fault_free_set) if len(true_fault_free_set) > 0 else 1

    # 详细对比信息
    false_positives = diagnosed_fault_set - true_fault_set  # 误诊为故障的无故障节点
    false_negatives = true_fault_set - diagnosed_fault_set  # 漏诊的故障节点
    correct_diagnoses = (diagnosed_fault_set & true_fault_set) | (diagnosed_fault_free_set & true_fault_free_set)

    # 统计"所有邻居都是故障节点"的情况
    isolated_fault_free_nodes = 0
    for node in true_fault_free_set:
        if has_all_faulty_neighbors(node, true_fault_set, graph):
            isolated_fault_free_nodes += 1

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'fpr': fpr,  # 新增FPR指标
        'f1_score': f1_score,
        'tnr': tnr,
        'true_positive': true_positive,
        'false_positive': false_positive,
        'true_negative': true_negative,
        'false_negative': false_negative,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'correct_diagnoses': correct_diagnoses,
        'true_fault_set': true_fault_set,
        'diagnosed_fault_set': diagnosed_fault_set,
        'isolated_fault_free_nodes': isolated_fault_free_nodes
    }


def format_node_set(node_set, max_display=20):
    """
    格式化节点集合的显示，限制最大显示数量
    """
    nodes_list = sorted(list(node_set))
    if len(nodes_list) <= max_display:
        return str(nodes_list)
    else:
        return str(nodes_list[:max_display]) + f" ... (共{len(nodes_list)}个)"


def run_multiple_trials(n, num_faults, num_trials=100, verbose_single=False, h=0, r=2):
    """
    运行多次试验并计算平均指标
    h: h-extra条件中的h值
    r: r-component条件中的r值
    """
    print(f"正在生成超立方体Q_{n}...")
    graph = generate_hypercube(n)
    nodes = list(graph.nodes())
    print(f"生成完成: 顶点数 = {len(nodes)}, 边数 = {graph.number_of_edges()}")

    # 存储每次试验的结果
    all_results = []
    successful_trials = 0
    valid_fault_sets = 0  # 统计有效故障集的数量

    print(f"\n开始进行 {num_trials} 次试验...")
    start_time = time.time()

    for trial in range(num_trials):
        if (trial + 1) % 10 == 0:
            elapsed_time = time.time() - start_time
            print(f"已完成 {trial + 1}/{num_trials} 次试验, 用时: {elapsed_time:.2f}秒")

        # 初始化故障集（要求满足h-extra-r-component点割条件）
        true_fault_set = initialize_fault_set_with_condition(graph, num_faults, h, r,
                                                             verbose=verbose_single and trial == 0)

        # 统计有效故障集
        if is_h_extra_r_component_cut(graph, true_fault_set, h, r):
            valid_fault_sets += 1

        # 使用新的算法进行诊断
        if verbose_single and trial == 0:
            # 只有第一次试验显示详细过程
            print(f"\n=== 第{trial + 1}次试验详细过程 ===")
            print(f"真实故障节点坐标: {format_node_set(true_fault_set)}")

            # 显示故障集是否满足条件
            if is_h_extra_r_component_cut(graph, true_fault_set, h, r):
                print(f"故障集满足h={h}, r={r}条件")
            else:
                print(f"故障集不满足h={h}, r={r}条件")

            # 显示是否存在"所有邻居都是故障节点"的情况
            isolated_nodes = []
            for node in set(nodes) - true_fault_set:
                if has_all_faulty_neighbors(node, true_fault_set, graph):
                    isolated_nodes.append(node)
            if isolated_nodes:
                print(f"存在{len(isolated_nodes)}个无故障节点其所有邻居都是故障节点: {format_node_set(isolated_nodes)}")

            diagnosed_fault_free_set, diagnosed_fault_set = new_pmc_diagnosis_algorithm(
                graph, true_fault_set, verbose=True)
            print(f"诊断出的故障节点坐标: {format_node_set(diagnosed_fault_set)}")
        else:
            diagnosed_fault_free_set, diagnosed_fault_set = new_pmc_diagnosis_algorithm(
                graph, true_fault_set, verbose=False)

        # 评估诊断结果（包含详细对比）
        evaluation = evaluate_diagnosis_with_details(true_fault_set, diagnosed_fault_set, diagnosed_fault_free_set,
                                                     nodes, graph, trial)
        all_results.append(evaluation)

        # 统计成功找到可靠对的试验次数
        if len(diagnosed_fault_free_set) > 0:
            successful_trials += 1

        # 显示单次试验的误诊情况（仅显示有误诊的试验）
        if verbose_single and trial == 0 or (
                len(evaluation['false_positives']) > 0 or len(evaluation['false_negatives']) > 0):
            print(f"\n第{trial + 1}次试验误诊分析:")
            if len(evaluation['false_positives']) > 0:
                print(f"  无故障节点被误诊为故障节点: {format_node_set(evaluation['false_positives'])}")
            else:
                print(f"  无故障节点被误诊为故障节点: 无")

            if len(evaluation['false_negatives']) > 0:
                print(f"  故障节点被误诊为无故障节点: {format_node_set(evaluation['false_negatives'])}")
            else:
                print(f"  故障节点被误诊为无故障节点: 无")

    # 计算平均指标
    avg_accuracy = sum(r['accuracy'] for r in all_results) / num_trials
    avg_precision = sum(r['precision'] for r in all_results) / num_trials
    avg_recall = sum(r['recall'] for r in all_results) / num_trials
    avg_fpr = sum(r['fpr'] for r in all_results) / num_trials  # 新增平均FPR
    avg_f1_score = sum(r['f1_score'] for r in all_results) / num_trials
    avg_tnr = sum(r['tnr'] for r in all_results) / num_trials  # 新增平均TNR
    avg_true_positive = sum(r['true_positive'] for r in all_results) / num_trials
    avg_false_positive = sum(r['false_positive'] for r in all_results) / num_trials
    avg_true_negative = sum(r['true_negative'] for r in all_results) / num_trials
    avg_false_negative = sum(r['false_negative'] for r in all_results) / num_trials
    avg_isolated_nodes = sum(r['isolated_fault_free_nodes'] for r in all_results) / num_trials

    # 计算标准差
    accuracy_std = (sum((r['accuracy'] - avg_accuracy) ** 2 for r in all_results) / num_trials) ** 0.5
    precision_std = (sum((r['precision'] - avg_precision) ** 2 for r in all_results) / num_trials) ** 0.5
    recall_std = (sum((r['recall'] - avg_recall) ** 2 for r in all_results) / num_trials) ** 0.5
    tnr_std = (sum((r['tnr'] - avg_tnr) ** 2 for r in all_results) / num_trials) ** 0.5  # 新增TNR标准差
    accuracy_std = (sum((r['accuracy'] - avg_accuracy) ** 2 for r in all_results) / num_trials) ** 0.5
    precision_std = (sum((r['precision'] - avg_precision) ** 2 for r in all_results) / num_trials) ** 0.5
    recall_std = (sum((r['recall'] - avg_recall) ** 2 for r in all_results) / num_trials) ** 0.5
    fpr_std = (sum((r['fpr'] - avg_fpr) ** 2 for r in all_results) / num_trials) ** 0.5  # 新增FPR标准差
    tnr_std = (sum((r['tnr'] - avg_tnr) ** 2 for r in all_results) / num_trials) ** 0.5

    # 统计误诊情况
    trials_with_false_positives = sum(1 for r in all_results if len(r['false_positives']) > 0)
    trials_with_false_negatives = sum(1 for r in all_results if len(r['false_negatives']) > 0)
    perfect_trials = sum(1 for r in all_results if len(r['false_positives']) == 0 and len(r['false_negatives']) == 0)
    trials_with_isolated_nodes = sum(1 for r in all_results if r['isolated_fault_free_nodes'] > 0)

    return {
        'avg_accuracy': avg_accuracy,
        'avg_precision': avg_precision,
        'avg_recall': avg_recall,
        'avg_fpr': avg_fpr,  # 新增平均FPR
        'avg_f1_score': avg_f1_score,
        'avg_tnr': avg_tnr,
        'avg_true_positive': avg_true_positive,
        'avg_false_positive': avg_false_positive,
        'avg_true_negative': avg_true_negative,
        'avg_false_negative': avg_false_negative,
        'avg_isolated_nodes': avg_isolated_nodes,
        'accuracy_std': accuracy_std,
        'precision_std': precision_std,
        'recall_std': recall_std,
        'fpr_std': fpr_std,  # 新增FPR标准差
        'tnr_std': tnr_std,
        'success_rate': successful_trials / num_trials,
        'valid_fault_sets': valid_fault_sets,
        'trials_with_false_positives': trials_with_false_positives,
        'trials_with_false_negatives': trials_with_false_negatives,
        'perfect_trials': perfect_trials,
        'trials_with_isolated_nodes': trials_with_isolated_nodes,
        'all_results': all_results,
        'graph_info': {
            'nodes': len(nodes),
            'edges': graph.number_of_edges(),
            'faults': num_faults
        }
    }


def main():
    """
    主函数
    """
    print("=" * 60)
    print("   PMC模型故障诊断算法")
    print("=" * 60)

    # 输入参数
    try:
        n = int(input("请输入维度 n (n ≥ 1): "))
        if n < 1:
            print("错误: n 必须 ≥ 1")
            return

        # 生成超立方体Q_n（用于获取节点数）
        test_graph = generate_hypercube(n)
        nodes = list(test_graph.nodes())
        total_nodes = len(nodes)

        # 输入故障节点百分比
        fault_percentage = float(input("请输入故障节点百分比 (0-100): "))
        if fault_percentage < 0 or fault_percentage > 100:
            print("错误: 故障节点百分比必须在 0-100 之间")
            return

        # 计算故障节点数量
        num_faults = int(total_nodes * fault_percentage / 100)
        if num_faults < 1:
            num_faults = 1
        if num_faults >= total_nodes:
            num_faults = total_nodes - 1

        print(f"根据 {fault_percentage}% 的故障率，计算得到故障节点数: {num_faults}")

        # 输入h和r参数
        h = int(input("请输入h值 (h ≥ 0): "))
        if h < 0:
            print("错误: h 必须 ≥ 0")
            return

        r = int(input("请输入r值 (r ≥ 2): "))
        if r < 2:
            print("错误: r 必须 ≥ 2")
            return

        # 输入试验次数
        num_trials = int(input("请输入试验次数 (默认100): ") or "100")
        if num_trials < 1:
            print("错误: 试验次数必须 ≥ 1")
            return

        show_single_verbose = input("是否显示单次试验详细过程? (y/n, 默认n): ").lower() == 'y'

        print(f"\n试验配置信息:")
        print(f"维度 n: {n}")
        print(f"故障节点百分比: {fault_percentage}%")
        print(f"故障节点数: {num_faults}")
        print(f"h值: {h}")
        print(f"r值: {r}")
        print(f"试验次数: {num_trials}")
        print(f"总节点数: {total_nodes}")
        print(f"无故障节点数: {total_nodes - num_faults}")

        # 运行多次试验
        results = run_multiple_trials(n, num_faults, num_trials, show_single_verbose, h, r)

        # 显示平均结果
        print("\n" + "=" * 60)
        print(f"             {num_trials}次试验统计分析")
        print("=" * 60)

        # 显示统计信息
        print(f"\n图结构信息:")
        print(f"总节点数: {results['graph_info']['nodes']}")
        print(f"边数: {results['graph_info']['edges']}")
        print(f"故障节点数: {results['graph_info']['faults']}")
        print(f"故障节点百分比: {results['graph_info']['faults'] / results['graph_info']['nodes'] * 100:.2f}%")
        print(f"满足h={h}, r={r}条件的故障集比例: {results['valid_fault_sets']}/{num_trials}")

        print(f"\n平均诊断统计:")
        print(f"平均真正例(TP): {results['avg_true_positive']:.2f}")
        print(f"平均假正例(FP): {results['avg_false_positive']:.2f}")
        print(f"平均真反例(TN): {results['avg_true_negative']:.2f}")
        print(f"平均假反例(FN): {results['avg_false_negative']:.2f}")

        print(f"平均准确率(ACCR): {results['avg_accuracy']:.4f} (±{results['accuracy_std']:.4f})")
        print(f"平均精确率(Precision): {results['avg_precision']:.4f} (±{results['precision_std']:.4f})")
        print(f"平均召回率(TPR): {results['avg_recall']:.4f} (±{results['recall_std']:.4f})")
        print(f"平均假阳性率(FPR): {results['avg_fpr']:.4f} (±{results['fpr_std']:.4f})")  # 新增FPR显示
        print(f"平均真负率(TNR): {results['avg_tnr']:.4f} (±{results['tnr_std']:.4f})")
        print(f"平均F1分数(F1-score): {results['avg_f1_score']:.4f}")

    except ValueError:
        print("错误: 请输入有效的数字")
    except Exception as e:
        print(f"程序执行出错: {e}")


if __name__ == "__main__":
    main()