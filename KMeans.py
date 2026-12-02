import random as rn
import matplotlib.pyplot as plt


# ==========================
# CONFIGURATION
# ==========================

NUM_POINTS = 100
GRID_SIZE = 100
K = 6

DISTANCE_TOLERANCE = 0.5
CONVERGENCE_TOLERANCE = 0.001

points = [
    [rn.randint(0, GRID_SIZE), rn.randint(0, GRID_SIZE)]
    for _ in range(NUM_POINTS)
]


# ==========================
# K-MEANS FUNCTIONS
# ==========================

def generate_centers():
    return [
        [rn.randint(0, GRID_SIZE), rn.randint(0, GRID_SIZE)]
        for _ in range(K)
    ]


def compute_distances(points, centers):
    distances = []

    for point in points:
        nearest_distance = float('inf')
        nearest_center = None

        for i, center in enumerate(centers):
            distance = (
                (point[0] - center[0]) ** 2 +
                (point[1] - center[1]) ** 2
            ) ** 0.5

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_center = i

        distances.append([nearest_distance, nearest_center])

    return distances


def compute_new_centers(points, distances):
    new_centers = [[0, 0] for _ in range(K)]
    counts = [0] * K

    for point, distance in zip(points, distances):
        cluster = distance[1]

        new_centers[cluster][0] += point[0]
        new_centers[cluster][1] += point[1]

        counts[cluster] += 1

    for i in range(K):
        if counts[i] > 0:
            new_centers[i][0] /= counts[i]
            new_centers[i][1] /= counts[i]

    return new_centers


def average_distance(distances):
    return sum(d[0] for d in distances) / len(distances)


def has_converged(old_centers, new_centers):
    for old, new in zip(old_centers, new_centers):
        distance = (
            (old[0] - new[0]) ** 2 +
            (old[1] - new[1]) ** 2
        ) ** 0.5

        if distance > CONVERGENCE_TOLERANCE:
            return False

    return True


# ==========================
# EXPERIMENT DATA
# ==========================

cluster_centers = generate_centers()

iteration = 0
attempt_number = 1

average_distances = []
attempt_history = []
all_final_centers = []
attempt_final_distances = []

convergence_groups = []

comparison_mode = False
current_attempt_saved = False
current_attempt_converged = False


# ==========================
# FIGURE SETUP
# ==========================

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 8))

fig.subplots_adjust(
    left=0.20,
    right=0.80,
    bottom=0.12,
    top=0.90,
    wspace=0.5
)

ax.set_box_aspect(1)
ax2.set_box_aspect(1)


# ==========================
# ATTEMPT MANAGEMENT
# ==========================

def save_attempt():
    global current_attempt_saved

    if current_attempt_saved or not current_attempt_converged:
        return

    attempt_history.append(average_distances.copy())
    all_final_centers.append([center.copy() for center in cluster_centers])
    attempt_final_distances.append(average_distances[-1])

    current_attempt_saved = True

def simulate_runs(number_of_runs=10):
    global attempt_number

    for _ in range(number_of_runs):

        centers = generate_centers()
        distances_history = []

        # Run initial assignment
        distances = compute_distances(points, centers)
        distances_history.append(average_distance(distances))

        # Iterate until convergence
        for _ in range(1000):

            new_centers = compute_new_centers(points, distances)

            converged = has_converged(
                centers,
                new_centers
            )

            centers = new_centers

            distances = compute_distances(points, centers)
            distances_history.append(average_distance(distances))

            if converged:
                break

        # Save completed attempt
        attempt_history.append(distances_history)
        all_final_centers.append(
            [center.copy() for center in centers]
        )
        attempt_final_distances.append(distances_history[-1])

        attempt_number += 1

    # Refresh both graphs
    if comparison_mode:
        show_comparison()
    else:
        update_distance_graph()


# ==========================
# GROUPING SOLUTIONS
# ==========================

def group_solutions():
    global convergence_groups

    convergence_groups = []

    for distance, centers in zip(
        attempt_final_distances,
        all_final_centers
    ):

        found_group = False

        for group in convergence_groups:
            if abs(distance - group['distance']) <= DISTANCE_TOLERANCE:
                group['attempts'].append(centers)
                group['distances'].append(distance)

                found_group = True
                break

        if not found_group:
            convergence_groups.append({
                'distance': distance,
                'attempts': [centers],
                'distances': [distance]
            })


# ==========================
# DISTANCE GRAPH
# ==========================

def update_distance_graph():
    ax2.clear()

    if comparison_mode:
        group_solutions()

        # Only calculate the best run in comparison mode
        best_run_index = None

        if attempt_final_distances:
            best_run_index = attempt_final_distances.index(
                min(attempt_final_distances)
            )

        for i, attempt in enumerate(attempt_history):
            colour = 'grey'

            for group_index, group in enumerate(convergence_groups):
                if any(
                    centers is all_final_centers[i]
                    for centers in group['attempts']
                ):
                    colour = f'C{group_index}'
                    break

            # Highlight best overall run
            if best_run_index is not None and i == best_run_index:
                colour = 'black'

            ax2.plot(
                range(len(attempt)),
                attempt,
                marker='o',
                color=colour,
                linewidth=2.5 if i == best_run_index else 1,
                label=f'Attempt {i + 1}'
            )

    else:
        # Normal mode: original colours
        for i, attempt in enumerate(attempt_history):
            ax2.plot(
                range(len(attempt)),
                attempt,
                marker='o',
                label=f'Attempt {i + 1}'
            )

        if average_distances:
            ax2.plot(
                range(len(average_distances)),
                average_distances,
                marker='o',
                linewidth=2,
                label=f'Attempt {attempt_number}'
            )

    ax2.set_title("Average Distance from Cluster Centres")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Average Distance")
    ax2.grid(True)

    if ax2.lines:
        ax2.legend(
            loc='center left',
            bbox_to_anchor=(1.25, 0.5),
            fontsize=8
        )

    fig.canvas.draw_idle()



# ==========================
# NORMAL CLUSTERING DISPLAY
# ==========================

def run_clustering():
    global cluster_centers, current_attempt_converged

    ax.clear()

    if iteration == 0:

        ax.scatter(
            [p[0] for p in points],
            [p[1] for p in points],
            c='blue'
        )

        ax.set_title("Initial Points")

    else:

        distances = compute_distances(points, cluster_centers)

        if iteration == 1:
            average_distances.append(average_distance(distances))

            ax.set_title("Initial Cluster Assignments")

        else:
            new_centers = compute_new_centers(points, distances)

            for i, point in enumerate(points):
                cluster = distances[i][1]

                ax.scatter(
                    point[0],
                    point[1],
                    c=f'C{cluster}'
                )

            for old, new in zip(cluster_centers, new_centers):
                ax.scatter(*old, c='red', marker='x')
                ax.scatter(*new, c='green', marker='x')

            cluster_centers = new_centers

            updated_distances = compute_distances(points, cluster_centers)

            average_distances.append(
                average_distance(updated_distances)
            )

            current_attempt_converged = has_converged(
                old_centers,
                new_centers
            )

            ax.set_title(f"K-means Iteration {iteration - 1}")

            if current_attempt_converged:
                ax.set_title("K-means Converged!")

        if iteration == 1:
            for i, point in enumerate(points):
                cluster = distances[i][1]

                ax.scatter(
                    point[0],
                    point[1],
                    c=f'C{cluster}'
                )

            for center in cluster_centers:
                ax.scatter(*center, c='red', marker='x')

    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)

    fig.canvas.draw_idle()

    update_distance_graph()


# ==========================
# COMPARISON DISPLAY
# ==========================

def show_comparison():
    ax.clear()

    ax.scatter(
        [p[0] for p in points],
        [p[1] for p in points],
        c='grey',
        alpha=0.15
    )

    group_solutions()

    # Find the best run overall
    best_run_index = attempt_final_distances.index(
        min(attempt_final_distances)
    )

    for i, group in enumerate(convergence_groups):
        colour = f'C{i}'

        for centers in group['attempts']:
            is_best = centers is all_final_centers[best_run_index]

            centre_colour = 'black' if is_best else colour
            marker_size = 180 if is_best else 120
            alpha = 1 if is_best else 0.5

            for center in centers:
                ax.scatter(
                    center[0],
                    center[1],
                    c=centre_colour,
                    marker='X',
                    s=marker_size,
                    alpha=alpha,
                    zorder=10 if is_best else 2
                )


        ax.scatter(
            [],
            [],
            c=colour,
            marker='X',
            label=f"Group {i + 1}: {len(group['attempts'])} runs"
        )

    # Best run legend
    ax.scatter(
        [],
        [],
        c='black',
        marker='X',
        s=150,
        label=f"Best overall: {min(attempt_final_distances):.2f}"
    )

    ax.set_title("Final Centres Grouped by Average Distance")
    ax.set_xlim(0, GRID_SIZE)
    ax.set_ylim(0, GRID_SIZE)

    if convergence_groups:
        ax.legend(
            loc='center right',
            bbox_to_anchor=(-0.25, 0.5),
            fontsize=8
        )

    fig.canvas.draw_idle()
    update_distance_graph()




# ==========================
# KEYBOARD CONTROLS
# ==========================

def on_key(event):
    global iteration, cluster_centers
    global average_distances, attempt_number
    global current_attempt_saved
    global current_attempt_converged
    global comparison_mode

    if event.key == 'enter':

        if comparison_mode or current_attempt_converged:
            return

        iteration += 1

        # Store previous centres for convergence detection
        global old_centers
        old_centers = [center.copy() for center in cluster_centers]

        run_clustering()

        if current_attempt_converged:
            save_attempt()

    elif event.key == ' ':

        save_attempt()

        cluster_centers = generate_centers()

        iteration = 0
        average_distances = []

        attempt_number += 1

        current_attempt_saved = False
        current_attempt_converged = False
        comparison_mode = False

        run_clustering()

    elif event.key == 'backspace':

        comparison_mode = not comparison_mode

        if comparison_mode:
            save_attempt()
            show_comparison()

        else:
            run_clustering()

    elif event.key == 'r':

        # Save current attempt if it has converged
        save_attempt()

        # Simulate 10 new attempts
        simulate_runs(10)



# ==========================
# START PROGRAM
# ==========================

fig.canvas.mpl_connect('key_press_event', on_key)

run_clustering()

plt.show()
