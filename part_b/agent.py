from env import HighwayEnv
import time
import random

numActions= 5
Actions= list(range(numActions))

def stateKey(speed, lane, minDist):
    return (speed, lane, tuple(minDist))

class Agent:

    def __init__(self, env: HighwayEnv, discount_factor = 0.99):
        self.env = env
        self.gamma= discount_factor
        # Q table initialisation
        self.Q= {}
        # counts track how many times (state, Actions) has been visited
        self.counts= {}
        # epsilon value E=1(Explores mostly at start) E=0.05(Explores sometimes)
        self.eps_start= 1.0
        self.eps_end= 0.1

    #This function checks if the Q entry (in Q-table) exists for the action
    def _ensure(self, key):
        if key not in self.Q:
            self.Q[key]= [0.0]*numActions
            self.counts[key]= [0]*numActions
        return self.Q[key]

    def learn_policy(self, time_budget):
        startTime= time.time()
        speed, lane, minDist= self.env.reset()
        state= stateKey(speed, lane, minDist)

        while True:
            elapsed= time.time()- startTime
            if elapsed>= time_budget:
                break
            frac= min(1.0, elapsed/time_budget) if time_budget> 0 else 1.0
            eps= self.eps_start + frac * (self.eps_end - self.eps_start)

            row= self._ensure(state)
            # Randomly choose a no. between [0,1) if no.<eps then explore (random action)
            if random.random()<eps:
                action= random.choice(Actions)
            # choose the number with the highest Q-value
            else:
                action= max(Actions, key=lambda a:row[a])

            (nSpeed, nLane, nMinDist), reward, done = self.env.step(action)
            nextState= stateKey(nSpeed, nLane, nMinDist)
            next_row= self._ensure(nextState)

            # finding the best next action according to Q-value
            best_next= max(next_row) if not done else 0.0
            self.counts[state][action]+=1
            alpha= 1.0/(1.0+ self.counts[state][action])**0.5
            td_target= reward + self.gamma*best_next
            row[action]+= alpha*(td_target- row[action])

            # if done==True then episode ended-> setup new environment
            if done:
                speed, lane, minDist= self.env.reset()
                state= stateKey(speed, lane, minDist)
            # else continue to next state
            else:
                state=nextState


    def get_action(self, speed, lane, minDist):
        #Convert the environment into Q-table key
        key= stateKey(speed, lane, minDist)
        row= self.Q.get(key)
        if row is None:
            return 0
        return max(Actions, key=lambda a:row[a])
