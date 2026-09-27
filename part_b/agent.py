from env import HighwayEnv
import time
import random

NUM_ACTIONS= 5
ACTIONS= list(range(NUM_ACTIONS))

def state_key(speed, lane, min_dist):
    return (speed, lane, tuple(min_dist))

class Agent:

    def __init__(self, env: HighwayEnv, discount_factor = 0.99):
        """
        Initialize the agent.
        Args:
            env: The HighwayEnv environment. Students may use the
                 environment to access its parameters and dynamics.
        """
        self.env = env
        self.gamma= discount_factor
        # Q table initialisation
        self.Q= {}
        # counts track how many times (state, actions) has been visited
        self.counts= {}
        # epsilon value E=1(Explores mostly at start) E=0.05(Explores sometimes)
        self.eps_start= 1.0
        self.eps_end= 0.05

    #This function checks if the Q entry (in Q-table) exists for the action
    def _ensure(self, key):
        if key not in self.Q:
            self.Q[key]= [0.0]*NUM_ACTIONS
            self.counts[key]= [0]*NUM_ACTIONS
        return self.Q[key]

    def learn_policy(self, time_budget):
        """
        Learn a policy for controlling the car.

        Args:
            time: Maximum time in seconds allowed for learning.

        The learned policy should be stored internally and used by
        `get_action()`.

        Returns:
            None
        """
        start_time= time.time()
        speed, lane, min_dist= self.env.reset()
        state= state_key(speed, lane, min_dist)

        while True:
            elapsed= time.time()- start_time
            if elapsed>= time_budget:
                break
            frac= min(1.0, elapsed/time_budget) if time_budget> 0 else 1.0
            eps= self.eps_start + frac * (self.eps_end - self.eps_start)

            row= self._ensure(state)
            # Randomly choose a no. between [0,1) if no.<eps then explore (random action)
            if random.random()<eps:
                action= random.choice(ACTIONS)
            # choose the number with the highest Q-value
            else:
                action= max(ACTIONS, key=lambda a:row[a])

            (n_speed, n_lane, n_min_dist), reward, done = self.env.step(action)
            next_state= state_key(n_speed, n_lane, n_min_dist)
            next_row= self._ensure(next_state)

            # finding the best next action according to Q-value
            best_next= max(next_row) if not done else 0.0
            self.counts[state][action]+=1
            alpha= 1.0/(1.0+ self.counts[state][action])**0.5
            td_target= reward + self.gamma*best_next
            row[action]+= alpha*(td_target- row[action])

            # if done==True then episode ended-> setup new environment
            if done:
                speed, lane, min_dist= self.env.reset()
                state= state_key(speed, lane, min_dist)
            # else continue to next state
            else:
                state=next_state


    def get_action(self, speed, lane, min_dist):
        """
        Select an action for the current state.

        Args:
            speed: Current speed of the controlled car.
            lane: Current lane of the controlled car.
            min_dist: A list where min_dist[i] represents the minimum
                distance between the controlled car and another car
                in lane i.

        Returns:
            int: An action from the following set:

                ACTION_INCREASE_SPEED = 0
                ACTION_DECREASE_SPEED = 1
                ACTION_INCREASE_LANE = 2
                ACTION_DECREASE_LANE = 3
                ACTION_NO_OP = 4
        """
        #Convert the environment into Q-table key
        key= state_key(speed, lane, min_dist)
        row= self.Q.get(key)
        if row is None:
            return 0
        return max(ACTIONS, key=lambda a:row[a])
