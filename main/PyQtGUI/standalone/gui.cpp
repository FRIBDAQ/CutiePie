#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <Python.h>
#include "CPyHelper.h"
#include <cstdint>
#include <errno.h>
#ifdef __unix__
#include <unistd.h>
#endif

#if defined(_WIN64) || defined(_WIN32)
#include <io.h>
#include <corecrt_io.h>
#include <direct.h>
#define INSTALLED_IN "C:\\CutiePie"
#define F_OK 0
#define access(a,b) _access(a,b)
#define getcwd(a,b) _getcwd(a,b)
#endif

// A user's Main.py copied from Skel before the algorithm plug-ins were removed
// imports modules that are gone (algo_factory and others), so it stops before
// any window opens. Every such copy names algo_factory.
static bool isOutdatedMain(const std::string& path)
{
  std::ifstream in(path.c_str());
  std::string line;
  while (std::getline(in, line)) {
    if (line.find("algo_factory") != std::string::npos) return true;
  }
  return false;
}

int main(int argc, char *argv[])
{
  CPyHelper pInstance;

  std::string instPath(INSTALLED_IN);
  std::string filename = instPath + "/Script/Main.py";
  
  if(!getenv("USERDIR")){
    if (access("fit_skel_creator.py", F_OK) != -1 && access("algo_skel_creator.py", F_OK) != -1) {
        std::cout<<"\n \tUses .py files defined in the current directory, ex: fit_skel_creator.py, algo_skel_creator.py\n"<<std::endl;
	if (access("Main.py", F_OK) != -1) {
	    std::cout << "Using Main.py from current directory" << std::endl;
	    char cwd[1024];
	    if(getcwd(cwd, 1024)) {
		instPath = cwd;
		filename = instPath + "/Main.py";
	    } else {
		std::cerr << "Failed to set cwd!!! Falling back to " << instPath << std::endl;
	    }
	}
    } else{
        std::cout << "\n \tIf you want to use your .py files, ex: fit_skel_creator.py, algo_skel_creator.py"<< std::endl;
        std::cout << "\tPlease define USERDIR env variable as the directory where your .py files are located"<< std::endl;
        std::cout << "\tEx: export USERDIR=/EXEMPLE/OF/PATH"<< std::endl;
        std::cout << "\tOr have those .py files in the current working directory\n"<< std::endl;
    }
  } else {
      const char* path = getenv("USERDIR"); // we know its set
      std::string path_string = path;
      std::cout << "Adding USERDIR: " << path_string << std::endl;
      std::string testfile = path_string + "/Main.py";
      if (access(testfile.c_str(), F_OK) != -1) {
	  instPath = path_string;
	  filename = instPath + "/Main.py";
      }
  }

  // An outdated Main.py of the user's is not run: CutiePie starts with the
  // installed one, and the window says so in a popup. The two paths go to
  // Python in sys.cutiepie_outdated_main, which GUI.py reads; an environment
  // variable set here would not reach the script.
  std::string installedMain = std::string(INSTALLED_IN) + "/Script/Main.py";
  if (filename != installedMain && isOutdatedMain(filename)) {
    std::string skelMain = std::string(INSTALLED_IN) + "/Skel/Main.py";
    std::cout << "\n\t" << filename << " is from an older CutiePie and cannot be used." << std::endl;
    std::cout << "\tStarting with " << installedMain << " instead." << std::endl;
    std::cout << "\tCopy the new " << skelMain << " and add your fit functions to it.\n" << std::endl;
    PyObject *info = Py_BuildValue("(ss)", filename.c_str(), skelMain.c_str());
    if (info != NULL) {
      PySys_SetObject("cutiepie_outdated_main", info);
      Py_DECREF(info);
    } else {
      PyErr_Clear();
    }
    filename = installedMain;
  }

  try {
    PyObject *obj = Py_BuildValue("s", filename.c_str());
    FILE *file = _Py_fopen_obj(obj, "r");
    if(file != NULL) {
      PyRun_SimpleFile(file, filename.c_str());
    }
    else {
      std::string errmsg = "Cannot open QtPy main from: " + filename;
      throw std::invalid_argument(errmsg);
    }
  }
  catch (std::exception& e)
  {
    std::cout << e.what() << '\n';
  }

  return 0;
}

