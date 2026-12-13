#!/bin/bash


pandoc -s README.md -o readme_output.html || exit
firefox readme_output.html &> /dev/null
