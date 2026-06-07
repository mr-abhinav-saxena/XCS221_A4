import random#, unittest, sys, copy, argparse, inspect
import test_pacman#, time, layout, textDisplay
import math


SEED = 'testing'

def test_performance():
  """
  Runs their expectimax agent a few times and checks for victory!
  """
  random.seed(SEED)
  nGames = 20

  #print(('Running your agent %d times to compute the average score...' % nGames))
  #print(('The timeout message (if any) is obtained by running the game once, rather than %d times' % nGames))
  params = '-l smallClassic -p ExpectimaxAgent -a evalFn=better -q -n %d -c' % nGames
  games = test_pacman.runGames(**test_pacman.readCommand(params.split(' ')))
  #timeouts = [game.agentTimeout for game in games].count(True)
  wins = [game.state.isWin() for game in games].count(True)
  averageWinScore = 0
  std_WinScore = 0
  all_scores = [game.state.getScore() for game in games]
  averageScore = sum(all_scores) / len(all_scores)
  scores = [game.state.getScore() for game in games if game.state.isWin()]
  averageWinScore = sum(scores) / len(scores)
  std_WinScore = math.sqrt(sum((score - averageWinScore) ** 2 for score in scores) / len(scores))
  win_rate = wins / nGames * 100
  #print(('Average score of winning games: %d \n' % averageWinScore))
  #print(('Std dev scores in winning games: %d \n' % std_WinScore))
  return averageScore, win_rate, wins, averageWinScore, std_WinScore

