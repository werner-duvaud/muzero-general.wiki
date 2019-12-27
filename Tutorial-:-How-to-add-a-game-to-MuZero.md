You first need to create a your-game-name.py file in the folder "games" with the configuration and the game class. See details below.

Then you just need to edit the end of the muzero.py file with :
```python
muzero = MuZero("lunarlander")
muzero.load_model()
muzero.train()
muzero.test()
```