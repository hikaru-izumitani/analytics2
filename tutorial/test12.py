class BankAccount:
    def __init__(self,account_number, balance):
        self.__acount_number = account_number
        self.__balance = balance
    
    def deposit(self, amount):
        if amount > 0:
            self.__balance