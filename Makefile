CC = gcc
CFLAGS = -O3 -Wall -Werror -fopenmp
LDLIBS = -lm

all: lab5

lab5: lab5.c
	$(CC) $(CFLAGS) -o lab5 lab5.c $(LDLIBS)

clean:
	rm -f lab5
