#!/bin/python


# system import
import sys
import subprocess as sp


scripts_dir='./scripts'
src_dir='./src'


# help in case i forget
def help():
  print('usage : python cli_manager.py <arg1> <arg2>')
  print('flags :')
  print('  setup : setup the python virtual enviroment and install the packages needed')
  print('  venv : guide for going into the virtual enviroment shell')
  print('  jupyter : start the jupyter server')
  print('  main : run the main.py file')

# main function
if __name__ == '__main__':
  arglen = len(sys.argv)
  arg1 = ''
  arg2 = ''
  # get the 1st and 2nd arguments
  if arglen > 1:
    arg1 = sys.argv[1]
  if arglen > 2:
    arg2 = sys.argv[2]
  print(f'[info] ', sys.argv)
  # match the options
  if arg1 == 'setup':
    # run the setup script
    print('[+] running the setup ...')
    sp.run([f'python', f'{scripts_dir}/setup.py'])
  elif arg1 == 'venv':
    print('[!] run : source .venv/bin/activate')
    print('[!] to exit : deactivate')
  elif arg1 == 'jupyter':
    print('[+] starting the jupyter server ...')
    sp.run([f'{scripts_dir}/start_jupyter.sh'])
  elif arg1 == 'main':
    sp.run([f'python', f'{src_dir}/main.py'])
  # if did not match
  else:
      if arg1 != '':
        print('[-] cli arguments did not match options')
      help()
