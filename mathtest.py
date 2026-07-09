import math
import random

a = random.Random().randint(1,100)

print(a)

b = random.Random().shuffle([1,2,3,4,5])
c = ["a", "b","c","d","e"]
random.shuffle(c)
print(b)
print(c)
random.shuffle(c)
print(c)