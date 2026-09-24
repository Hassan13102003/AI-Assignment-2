import time
from collections import deque
from itertools import product

UP, DOWN, LEFT, RIGHT = 0,1,2,3
ACTIONS=(UP, DOWN, LEFT, RIGHT)
DELTA = {UP: (1,0),
         DOWN: (-1,0),
         LEFT: (0,-1),
         RIGHT: (0,1)
         }

LAND_CHAR = "L"
PIRATE1_CHAR = "1"
PIRATE2_CHAR = "2"
PIRATE_AREA_CHAR = "!"
TREASURE_CHAR = "T"
FORT_CHAR = "F"
SHIP_CHAR = "S"

def parse_layout(layout_file):
    with open(layout_file) as f:
        rows=f.readlines()
    N=len(rows)
    ship=fort=p1=p2=None
    land, treasures, pirate_area=set(), [], set()
    for i, row in enumerate(rows):
        row=row.strip()
        for j, c in enumerate(row):
            pos=(i, j)
            if c==SHIP_CHAR:
                ship=pos
            elif c==LAND_CHAR:
                land.add(pos)
            elif c==TREASURE_CHAR:
                treasures.append(pos)
            elif c==FORT_CHAR:
                fort=pos
            elif c==PIRATE1_CHAR:
                p1=pos
                pirate_area.add(pos)
            elif c==PIRATE2_CHAR:
                p2=pos;
                pirate_area.add(pos)
            elif c==PIRATE_AREA_CHAR:
                pirate_area.add(pos)

    return {
        "N": N, "ship": ship, "fort": fort, "p1": p1, "p2": p2,
        "land": land, "treasures": tuple(treasures), "pirate_area": pirate_area,
    }

def parse_probs(probe_file):
    with open(probe_file) as f:
        lines=[l.strip() for l in f if l.strip()!=""]
    ps=float(lines[0])
    p1_probs=list(map(float, lines[1].split()))
    p2_probs = list(map(float, lines[2].split()))
    Rs, Rt, Rf, Rp=map(float, lines[3].split())
    gamma=float(lines[4])
    return {
        "ps": ps, "p1_probs": p1_probs, "p2_probs": p2_probs,
        "Rs": Rs, "Rt": Rt, "Rf": Rf, "Rp": Rp, "gamma": gamma
    }

def flood_fill(start, cells):
    #Finding the pirates region by using BFS
    seen={start}
    q=deque([start])
    while q:
        ci, cj=q.popleft()
        for di, dj in ((1,0), (-1,0), (0,1), (0,-1)):
            nb=(ci+di, cj+dj)
            if nb in cells and nb not in seen:
                seen.add(nb)
                q.append(nb)
    return seen

class Agent:

    def __init__(self, layout_file, prob_file):
        """
        Initialize the agent.

        Args:
            layout_file: Path to the grid layout file.
            prob_file: Path to the file containing environment probabilities.

        You may use this function to:
            - Read and store the grid layout.
            - Read and store transition probabilities.
            - Identify important locations such as the fort.
            - Construct the state space and transition model.
            - Initialize any data structures required for learning.
        """
        L = parse_layout(layout_file)
        P = parse_probs(prob_file)

        self.N = L["N"]
        self.land = L["land"]
        self.fort = L["fort"]
        self.treasures_all = L["treasures"]  # tuple of 2 positions

        self.gamma = P["gamma"]
        self.ps = P["ps"]
        self.p1_probs = P["p1_probs"]  # order: UP, DOWN, LEFT, RIGHT
        self.p2_probs = P["p2_probs"]
        self.Rs, self.Rt, self.Rf, self.Rp = P["Rs"], P["Rt"], P["Rf"], P["Rp"]

        combined_area = L["pirate_area"]
        self.p1_region = sorted(flood_fill(L["p1"], combined_area))
        self.p2_region = sorted(flood_fill(L["p2"], combined_area))

        self.V = {}
        self.policy = {}

    #Checking if the new position is inside the grid
    def in_grid(self, pos):
        i, j=pos
        return 0<=i<self.N and 0<=j<self.N

    def ship_move_dist(self, pos, action):
        outcomes={}
        for a in ACTIONS:
            prob=self.ps if a == action else (1-self.ps)/3
            di, dj = DELTA[a]
            nxt=(pos[0]+di, pos[1]+dj)
            if not self.in_grid(nxt) or nxt in self.land:
                nxt=pos
            outcomes[nxt] = outcomes.get(nxt, 0.0) + prob
        return list(outcomes.items())

    #Calculating the pirates region
    def pirate_move_dist(self, pos, region, probs):
        outcomes = {}
        for idx, a in enumerate(ACTIONS):
            p = probs[idx]
            if p == 0.0:
                continue
            di, dj = DELTA[a]
            nxt = (pos[0] + di, pos[1] + dj)
            # If moving out of its region, pirate stays in current position
            if nxt not in region:
                nxt = pos
            outcomes[nxt] = outcomes.get(nxt, 0.0) + p

        # If for any reason outcomes is empty (e.g. all 0 probs), default to staying put
        if not outcomes:
            return [(pos, 1.0)]

        return list(outcomes.items())

    #Check is the state is a terminal state
    def is_terminal(self, state):
        ship, p1, p2, _ = state
        return ship==self.fort or ship==p1 or ship==p2

    #Mathematical MDP Model
    def transitions(self, state, action):
        ship, p1, p2, tr=state
        ship_out=self.ship_move_dist(ship, action)
        p1_out=self.pirate_move_dist(p1, self.p1_region, self.p1_probs)
        p2_out = self.pirate_move_dist(p2, self.p2_region, self.p2_probs)

        results=[]
        for sp, spp in ship_out:
            for p1p, p1pp in p1_out:
                pp1=spp*p1pp
                if p1pp==0:
                    continue
                for p2p, p2pp in p2_out:
                    prob=pp1*p2pp
                    if prob==0:
                        continue
                    reward=self.Rs
                    new_tr=tr
                    # Pirate collision reward is negative
                    if sp==p1p or sp==p2p:
                        reward+=self.Rp
                    # Fort reward is positive
                    elif sp==self.fort:
                        reward+=self.Rf
                    # treasure reward is positive
                    elif sp in tr:
                        reward+=self.Rt
                        #After Collecting treasure that treasure gets removed from the set
                        new_tr=tr-{sp}
                    # results append (next_state, Probability, Reward)
                    results.append(((sp, p1p, p2p, new_tr), prob, reward))
        return results

    #Builds the whole state_space for the problem
    def all_states(self):
        ship_cells= [(i,j) for i in range(self.N)
                           for j in range(self.N)
                           if (i,j) not in self.land]
        t=self.treasures_all
        treasure_subsets = []
        for mask in range(1<<(len(t))):
            subset= frozenset(t[k] for k in range(len(t)) if mask & (1<<k))
            treasure_subsets.append(subset)
        for ship, p1, p2, tr in product(ship_cells, self.p1_region, self.p2_region, treasure_subsets):
            yield (ship, p1, p2, tr)

    #--------------------VALUE ITERATION ALGORITHM---------------------
    def learn_policy(self, time_budget):
        start = time.time()
        states = list(self.all_states())
        gamma = self.gamma

        # Precompute transitions
        transitions = {}
        # Iterate over each state
        for s in states:
            if self.is_terminal(s):
                continue
            transitions[s] = {a: self.transitions(s, a) for a in ACTIONS}
            # use less than 70% of time for precomputation
            if time.time() - start > time_budget * 0.75:
                break

        V = {s: 0.0 for s in states}
        theta = 1e-5

        while time.time() - start < time_budget:
            delta = 0.0
            new_V = dict(V)

            for s in states:
                if self.is_terminal(s):
                    new_V[s] = 0.0
                    continue
                best_q = float("-inf")
                trans_for_s = transitions.get(s)
                for a in ACTIONS:
                    outcomes = trans_for_s[a] if trans_for_s else self.transitions(s, a)
                    q = sum(p * (r + gamma * V[ns]) for ns, p, r in outcomes)
                    if q > best_q:
                        best_q = q
                new_V[s] = best_q
                d = abs(new_V[s] - V[s])
                if d > delta:
                    delta = d
            V = new_V

            # Store progress after every completed iteration for Value Iteration
            self.V = V
            policy = {}
            for s in states:
                if self.is_terminal(s):
                    continue
                trans_for_s = transitions.get(s)
                best_a, best_q = ACTIONS[0], float("-inf")
                for a in ACTIONS:
                    outcomes = trans_for_s[a] if trans_for_s else self.transitions(s, a)
                    q = sum(p * (r + gamma * V[ns]) for ns, p, r in outcomes)
                    if q > best_q:
                        best_q, best_a = q, a
                policy[s] = best_a
            self.policy = policy

            if delta < theta:
                break

    #This function is called by the environment
    def get_action(self, ship_location, pirate_locations, treasure_locations) -> int:
        """
        Choose an action for the current state.

        Args:
            ship_location: Tuple (x, y) representing the current
                location of the ship.

            pirate_locations: List containing the locations of all
                pirates. There can be at most 2 pirates.

            treasure_locations: List containing the locations of all
                treasures. There can be at most 2 treasures.

        Returns:
            An integer representing the selected action:

                0 -> UP
                1 -> DOWN
                2 -> LEFT
                3 -> RIGHT

        Note:
            This function may be called multiple times after
            `learn_policy()` has been executed.
        """
        p1, p2= pirate_locations[0], pirate_locations[1]
        tr= frozenset(treasure_locations)
        key= (ship_location, p1, p2, tr)

        if key in self.policy:
            return self.policy[key]

        best_a, best_q= ACTIONS[0], float("-inf")
        for a in ACTIONS:
            #Q function calculation formula Q(s,a)
            q= sum(p * (r+self.gamma*self.V.get(ns, 0.0))
                   for ns, p, r in self.transitions(key, a))
            if q>best_q:
                best_q, best_a= q, a
        #Returns the best action
        return best_a

