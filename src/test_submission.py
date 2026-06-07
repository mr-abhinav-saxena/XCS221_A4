from util import manhattanDistance
from game import Directions
import random, util
from collections import defaultdict #Added by Abhinav Saxena

from game import Agent
# BEGIN_HIDE
# END_HIDE

class ReflexAgent(Agent): 
  """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
  """
  def __init__(self):
    self.lastPositions = []
    self.dc = None


  def getAction(self, gameState):
    """
    getAction chooses among the best options according to the evaluation function.

    getAction takes a GameState and returns some Directions.X for some X in the set {North, South, West, East, Stop}
    ------------------------------------------------------------------------------
    Description of GameState and helper functions:

    A GameState specifies the full game state, including the food, capsules,
    agent configurations and score changes. In this function, the |gameState| argument
    is an object of GameState class. Following are a few of the helper methods that you
    can use to query a GameState object to gather information about the present state
    of Pac-Man, the ghosts and the maze.

    gameState.getLegalActions():
        Returns the legal actions for the agent specified. Returns Pac-Man's legal moves by default.

    gameState.generateSuccessor(agentIndex, action):
        Returns the successor state after the specified agent takes the action.
        Pac-Man is always agent 0.

    gameState.getPacmanState():
        Returns an AgentState object for pacman (in game.py)
        state.configuration.pos gives the current position
        state.getDirection() gives the travel vector

    gameState.getGhostStates():
        Returns list of AgentState objects for the ghosts

    gameState.getNumAgents():
        Returns the total number of agents in the game

    gameState.getScore():
        Returns the score corresponding to the current state of the game


    The GameState class is defined in pacman.py and you might want to look into that for
    other helper methods, though you don't need to.
    """
    # Collect legal moves and successor states
    legalMoves = gameState.getLegalActions()

    # Choose one of the best actions
    scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
    bestScore = max(scores)
    bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
    chosenIndex = random.choice(bestIndices) # Pick randomly among the best

    # BEGIN_HIDE
    # END_HIDE

    return legalMoves[chosenIndex]

  def evaluationFunction(self, currentGameState, action):
    """
    The evaluation function takes in the current and proposed successor
    GameStates (pacman.py) and returns a number, where higher numbers are better.

    The code below extracts some useful information from the state, like the
    remaining food (oldFood) and Pacman position after moving (newPos).
    newScaredTimes holds the number of moves that each ghost will remain
    scared because of Pacman having eaten a power pellet.
    """
    # Useful information you can extract from a GameState (pacman.py)
    successorGameState = currentGameState.generatePacmanSuccessor(action)
    newPos = successorGameState.getPacmanPosition()
    oldFood = currentGameState.getFood()
    newGhostStates = successorGameState.getGhostStates()
    newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

    # BEGIN_HIDE
    # END_HIDE
    return successorGameState.getScore()


def scoreEvaluationFunction(currentGameState):
  """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
  """
  return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
  """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
  """

  def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
    self.index = 0 # Pacman is always agent index 0
    self.evaluationFunction = util.lookup(evalFn, globals())
    self.depth = int(depth)

######################################################################################
# Problem 1b: implementing minimax

class MinimaxAgent(MultiAgentSearchAgent):
  """
    Your minimax agent (problem 1)
  """

  def getAction(self, gameState):
    """
      Returns the minimax action from the current gameState using self.depth
      and self.evaluationFunction. Terminal states can be found by one of the following:
      pacman won, pacman lost or there are no legal moves.

      Here are some method calls that might be useful when implementing minimax.

      gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

      gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

      gameState.getNumAgents():
        Returns the total number of agents in the game

      gameState.getScore():
        Returns the score corresponding to the current state of the game

      gameState.isWin():
        Returns True if it's a winning state

      gameState.isLose():
        Returns True if it's a losing state

      self.depth:
        The depth to which search should continue

    """
    pass
    # ### START CODE HERE ###
    num_agents = gameState.getNumAgents()

    # Define value of state for an agent at a certain depth
    def value(state, agent_index, depth):
        # Base Case: Check for terminal state
        if state.isWin() or state.isLose() or depth == 0:
            return self.evaluationFunction(state)
        # Recursive Case: Get max / min value based on agent type
        else:
            if agent_index == 0:  # Pacman (maximizing agent)
                return max_value(state, agent_index, depth)
            else:  # Ghosts (minimizing agents)
                return min_value(state, agent_index, depth)

    def max_value(state, agent_index, depth):
        v = float('-inf')
        next_agent_index = (agent_index + 1) % num_agents
        for action in state.getLegalActions(agent_index):
            successor_state = state.generateSuccessor(agent_index, action)
            # No need to decrease depth because current agent is Pacman (not the last ghost)
            v = max(v, value(successor_state, next_agent_index, depth))
        return v
    
    def min_value(state, agent_index, depth):
        v = float('inf')
        next_agent_index = (agent_index + 1) % num_agents
        for action in state.getLegalActions(agent_index):
            successor_state = state.generateSuccessor(agent_index, action)
            # Decrease depth only after all agents have played (i.e. next agent is again Pacman)
            v = min(v, value(successor_state, next_agent_index, depth - (1 if next_agent_index == 0 else 0)))
        return v
    
    score_action_map = defaultdict(list)
    for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
        successor_state = gameState.generateSuccessor(0, action)
        score = value(successor_state, 1, self.depth)  # Next agent is first ghost with index 1
        score_action_map[score].append(action)
    # Get the best score and corresponding actions
    best_score = max(score_action_map.keys())
    best_actions = score_action_map[best_score]
    #print(f'Score for depth {self.depth}: {best_score}')
    return random.choice(best_actions) # Return one of the best actions, if multiple



    #best_score = float('-inf')
    #best_action = []
    #for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
    #    successor_state = gameState.generateSuccessor(0, action)
    #    score = value(successor_state, 1, self.depth)  # Next agent is first ghost with index 1
    #    if score > best_score:
    #        best_score = score
    #        best_action = action       
    #print(f'Score for depth {self.depth}: {best_score}')
    #return best_action # Return first best action
    
    # ### END CODE HERE ###

######################################################################################
# Problem 2a: implementing alpha-beta

class AlphaBetaAgent(MultiAgentSearchAgent):
  """
    Your minimax agent with alpha-beta pruning (problem 2)
  """

  def getAction(self, gameState):
    """
      Returns the minimax action using self.depth and self.evaluationFunction
    """
    pass
    # ### START CODE HERE ###
    num_agents = gameState.getNumAgents()

    # Define value of state for an agent at a certain depth with alpha-beta pruning
    def value(state, agent_index, depth, alpha, beta):
        # Base Case: Check for terminal state
        if state.isWin() or state.isLose() or depth == 0:
            return self.evaluationFunction(state)
        # Recursive Case: Get max / min value based on agent type
        else:
            if agent_index == 0:  # Pacman (maximizing agent)
                return max_value(state, agent_index, depth, alpha, beta)
            else:  # Ghosts (minimizing agents)
                return min_value(state, agent_index, depth, alpha, beta)
            
    def max_value(state, agent_index, depth, alpha, beta):
        v = float('-inf')
        next_agent_index = (agent_index + 1) % num_agents
        for action in state.getLegalActions(agent_index):
            successor_state = state.generateSuccessor(agent_index, action)
            # No need to decrease depth because current agent is Pacman (not the last ghost)
            v = max(v, value(successor_state, next_agent_index, depth, alpha, beta))
            # Beta is min (top to current state) of upper bounds of minimizing player
            # If value of current state for an action by agent is greater than beta, no need to explore further
            if v > beta: 
                return v  # Beta cut-off
            alpha = max(alpha, v) # Update alpha (alpha is lower bound of maximizing player)
        return v

    def min_value(state, agent_index, depth, alpha, beta):
        v = float('inf')
        next_agent_index = (agent_index + 1) % num_agents
        for action in state.getLegalActions(agent_index):
            successor_state = state.generateSuccessor(agent_index, action)
            # Decrease depth only after all agents have played (i.e. next agent is again Pacman)
            v = min(v, value(successor_state, next_agent_index, depth - (1 if next_agent_index == 0 else 0), alpha, beta))
            # Alpha is max (top to current state) of lower bounds of maximizing player
            # If value of current state for an action by agent is less than alpha, no need to explore further
            if v < alpha:
                return v  # Alpha cut-off
            beta = min(beta, v) # Update beta (beta is upper bound of minimizing player)
        return v
    

    score_action_map = defaultdict(list)
    for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
        successor_state = gameState.generateSuccessor(0, action)
        score = value(successor_state, 1, self.depth, alpha=float("-inf"), beta=float("inf"))  # Next agent is first ghost with index 1
        score_action_map[score].append(action)
    # Get the best score and corresponding actions
    best_score = max(score_action_map.keys())
    best_actions = score_action_map[best_score]
    #print(f'Score for depth {self.depth}: {best_score}')
    return random.choice(best_actions) # Return one of the best actions, if multiple
    
    #best_score = float('-inf')
    #best_action = []
    #for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
    #    successor_state = gameState.generateSuccessor(0, action)
    #    score = value(successor_state, 1, self.depth, alpha=float("-inf"), beta=float("inf"))  # Next agent is first ghost with index 1
    #    if score > best_score:
    #        best_score = score
    #        best_action = action
    #print(f'Score for depth {self.depth}: {best_score}')
    #return best_action # Return first best action
  
    # ### END CODE HERE ###

######################################################################################
# Problem 3b: implementing expectimax

class ExpectimaxAgent(MultiAgentSearchAgent):
  """
    Your expectimax agent (problem 3)
  """

  def getAction(self, gameState):
    """
      Returns the expectimax action using self.depth and self.evaluationFunction

      All ghosts should be modeled as choosing uniformly at random from their
      legal moves.
    """
    pass
    # ### START CODE HERE ###
    num_agents = gameState.getNumAgents()

    # Define value of state for an agent at a certain depth
    def value(state, agent_index, depth):
        # Base Case: Check for terminal state
        if state.isWin() or state.isLose() or depth == 0:
            return self.evaluationFunction(state)
        # Recursive Case: Get max / expected value based on agent type
        else:
            if agent_index == 0:  # Pacman (maximizing agent)
                return max_value(state, agent_index, depth)
            else:  # Ghosts (random agents)
                return exp_value(state, agent_index, depth)
            
    def max_value(state, agent_index, depth):
        v = float('-inf')
        next_agent_index = (agent_index + 1) % num_agents
        for action in state.getLegalActions(agent_index):
            successor_state = state.generateSuccessor(agent_index, action)
            # No need to decrease depth because current agent is Pacman (not the last ghost)
            v = max(v, value(successor_state, next_agent_index, depth))
        return v
    
    def exp_value(state, agent_index, depth):
        v = 0
        next_agent_index = (agent_index + 1) % num_agents
        legal_actions = state.getLegalActions(agent_index)
        prob = 1 / len(legal_actions) if legal_actions else 0  # Uniform probability
        for action in legal_actions:
            successor_state = state.generateSuccessor(agent_index, action)
            # Decrease depth only after all agents have played (i.e. next agent is again Pacman)
            v += prob * value(successor_state, next_agent_index, depth - (1 if next_agent_index == 0 else 0))
        return v
    
    score_action_map = defaultdict(list)
    for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
        successor_state = gameState.generateSuccessor(0, action)
        score = value(successor_state, 1, self.depth)  # Next agent is first ghost with index 1
        score_action_map[score].append(action)
    # Get the best score and corresponding actions
    best_score = max(score_action_map.keys())
    best_actions = score_action_map[best_score]
    #print(f'Score for depth {self.depth}: {best_score}')
    return random.choice(best_actions) # Return one of the best actions, if multiple


    #best_score = float('-inf')
    #best_action = []
    #for action in gameState.getLegalActions(0):  # Pacman is agent with index 0
    #    successor_state = gameState.generateSuccessor(0, action)
    #    score = value(successor_state, 1, self.depth)  # Next agent is first ghost with index 1
    #    if score > best_score:
    #        best_score = score
    #        best_action.append(action)
    #print(f'Score for depth {self.depth}: {best_score}')
    #return best_action # Return first best action
    
    # ### END CODE HERE ###

######################################################################################
# Problem 4a (extra credit): creating a better evaluation function

def betterEvaluationFunction(currentGameState):
  """
    Your extreme, unstoppable evaluation function (problem 4).

    DESCRIPTION: <write something here so we know what you did>
  """
  pass
  # ### START CODE HERE ###

  # Notes:
  # Time Penalty: Each move reduces score by 1 point (handled by original score)
  # Food: 10 points for each food pellet eaten (handled by original score)
  # Win: 500 points for winning (handled by original score)
  # Lose: -500 points for losing (handled by original score)
  # Eat Ghost: 200 points for eating a scared ghost (handled by original score)
  # Eat Capsule: 50 points for eating a capsule (handled by original score)
  #SCARED_TIME = 40    # Moves ghosts are scared
  #COLLISION_TOLERANCE = 0.7 # How close ghosts must be to Pacman to kill
  #TIME_PENALTY = 1 # Number of points lost each round
  # Total Food in smallClassic game = 18*5 - 26 - 2 = 62

  # Useful information we can extract from a GameState (pacman.py)
  #ghost_states = currentGameState.getGhostStates()
  #pacman_state = currentGameState.getPacmanState()

  #pacman_positions = currentGameState.getPacmanPosition()
  #ghost_positions = [ghost.getPosition() for ghost in ghost_states]
  
  #ghost_states = currentGameState.getGhostStates()
  #pacman_state = currentGameState.getPacmanState()
  #scared_times = [ghostState.scaredTimer for ghostState in ghost_states]

  original_score = currentGameState.getScore()

  pacman_position = currentGameState.getPacmanPosition()
  food_grid = currentGameState.getFood()
  food_list = food_grid.asList()
  remaining_food = len(food_list)
  capsule_list = currentGameState.getCapsules()
  remaining_capsules = len(capsule_list)
  ghost_states = currentGameState.getGhostStates()

  closest_food_dist = min([manhattanDistance(pacman_position, food) for food in food_list], default=0)
  closest_ghost_dist = min([manhattanDistance(pacman_position, ghost.getPosition()) for ghost in ghost_states], default=0)
  closest_capsule_dist = min([manhattanDistance(pacman_position, capsule) for capsule in capsule_list], default=0)
  
  #remaining_moves_of_scared_ghost = 6 # Threshold for scared moves
  
  # If scared time is left, eat ghosts
  def eat_ghosts(ghost_states, pacman_position, closest_ghost_dist):
    scaredghost_dist_map = {}
    for ghost in ghost_states:
        if ghost.scaredTimer > remaining_moves_of_scared_ghost:
          dist = manhattanDistance(pacman_position, ghost.getPosition())
          scaredghost_dist_map[ghost] = dist
    # Eat closest scared ghost
    if scaredghost_dist_map: # There is at least one scared ghost
        # Return closed scared ghost distance
        closest_scared_ghost_distance = min(scaredghost_dist_map.values())
        return wt_closest_scared_ghost_dist / (closest_scared_ghost_distance + 1) #default weight = 200
    else:
        return wt_closest_ghost_dist / (closest_ghost_dist + 1)  # Avoid non-scared ghosts # default weight = -4

  
  # Modified score calculation
  
  #modified_score = original_score + 10 / (closest_food_dist + 1) + 50 / (closest_capsule_dist + 1) + eat_ghosts(ghost_states, pacman_position, closest_ghost_dist) + (62*10) / (remaining_food + 1) + (2*50) / (remaining_capsules + 1)
  modified_score = wt_original * original_score + wt_closest_food_dist / (closest_food_dist + 1) + wt_closest_capsule_dist / (closest_capsule_dist + 1) + eat_ghosts(ghost_states, pacman_position, closest_ghost_dist) + wt_remaining_food / (remaining_food + 1) + wt_remaining_capsules / (remaining_capsules + 1)

  #modified_score = original_score + (
  #                                  10 / (closest_food_dist + 1)
  #                                  + 85 / (closest_capsule_dist + 1) # (75, 1558, 46, 92) (90, 1580, 47, 92) (100, 1542, 44, 88)
  #                                  + 200 * (ghost_states[0].scaredTimer > remaining_moves_of_scared_ghost) * (ghost_states[1].scaredTimer > remaining_moves_of_scared_ghost) * (1/(closest_ghost_dist + 1)) # When both ghosts are scared
  #                                  + 200 * (ghost_states[0].scaredTimer > remaining_moves_of_scared_ghost) * (ghost_states[1].scaredTimer <= remaining_moves_of_scared_ghost) * (1/(manhattanDistance(pacman_position, ghost_states[0].getPosition()) + 1)) # When first ghost is scared
  #                                  + 200 * (ghost_states[0].scaredTimer <= remaining_moves_of_scared_ghost) * (ghost_states[1].scaredTimer > remaining_moves_of_scared_ghost) * (1/(manhattanDistance(pacman_position, ghost_states[1].getPosition()) + 1)) # When second ghost is scared                                    
  #                                  - 4 * (ghost_states[0].scaredTimer <= remaining_moves_of_scared_ghost) * (ghost_states[1].scaredTimer <= remaining_moves_of_scared_ghost)  / (closest_ghost_dist + 1) # When both ghosts are not scared
  #                                  + (62*10) / (remaining_food + 1)
  #                                  + (2*50) / (remaining_capsules + 1)
  #)

  return modified_score
  # ### END CODE HERE ###

# Abbreviation
better = betterEvaluationFunction

########################## EXPERIMENTATION CODE ##########################
from test_leaderboard import test_performance
import itertools
# Parametrized weights for the evaluation function
# Adjust these values for different experiments
experiment_parameters = {
    'remaining_moves_of_scared_ghost': [5],#6
    'wt_closest_scared_ghost_dist': [200],#200
    'wt_closest_ghost_dist': [-3.3],#-3.3
    'wt_original': [0.4],#0.4
    'wt_closest_food_dist': [10],#10
    'wt_closest_capsule_dist': [60],#50
    'wt_remaining_food': [620],#62*10
    'wt_remaining_capsules': [100] #2*50
}

with open('test_results.txt', 'w') as er:
   er.write('')  # Clear previous results
   er.close()

# Run grid search over all combinations of parameters
# You can uncomment and modify the code below to perform grid search experiments
for values in itertools.product(*experiment_parameters.values()):
    for i, key in enumerate(experiment_parameters.keys()):
        globals()[key] = values[i]
    params = dict(zip(experiment_parameters.keys(), values))
    print(f'Running experiment with parameters: {params}')
    averageScore, win_rate, wins, averageWinScore, std_WinScore = test_performance()

    # Log the results in a txt file
    with open('test_results.txt', 'a') as er:
        er.write(f'Parameters: {params}\n')
        er.write(f'Average Score: {averageScore}, Win Rate: {win_rate}%, Wins: {wins}, Average Win Score: {averageWinScore}, Std Dev Win Score: {std_WinScore}\n\n')
er.close()


#wt_original = 1                     # Weight for the original score
#wt_closest_scared_ghost_dist = 200          # Bonus for closest scared ghost
#wt_closest_ghost_dist = -4               # Penalty for closest non-scared ghost
#wt_closest_food_dist = 10   # Bonus for total scared ghost time
#wt_closest_capsule_dist = 50  # Bonus for distance to closest ghost
#wt_remaining_food = 62*10  # Penalty for distance to closest food
#wt_remaining_capsules = 2*50   # Multiplier for the capsule proximity term


########################## END EXPERIMENTATION CODE ##########################