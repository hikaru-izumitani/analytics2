class MyClass:
    def __init__(self):
        self.__private_var = "I am Private"
    def __private_method(self):
        return "This is a private method"
    def show_private(self):
        return self.__private_var
    
obj = MyClass()
print(obj.show_private())
print(obj._MyClass__private_method())