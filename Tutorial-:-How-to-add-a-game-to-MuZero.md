You first need to create a your-game-name.py file in the folder "games" with the configuration and the game class.
You should start from an example like [cartpole](https://github.com/werner-duvaud/muzero-general/blob/master/games/cartpole.py)

The `MuZeroConfig` class holds the parameters about the game, the self-play and the training.
The `Game` class is a wrapper through which the algorithm interacts with the desired game.

In the code, all actions are represented by a number. It's the `action_space` parameter. The legal actions are returned by the game as a list with the numbers of the actions authorized for each move.

It is recommanded to adapt `num_actors`, `self_play_delay`, `training_delay` to match the power of your computer.

Then you just need to edit the end of the muzero.py file with :
```python
muzero = MuZero("lunarlander")
muzero.train()
muzero.test()
```