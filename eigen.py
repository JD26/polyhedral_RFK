import time

import numpy as np
from scipy.special import expit
from scipy.spatial import ConvexHull

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.patches import Polygon
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import gmsh

from dolfinx import default_scalar_type
from dolfinx.io import gmshio
from dolfinx.fem.petsc import assemble_matrix

from mpi4py import MPI
from slepc4py import SLEPc
from petsc4py import PETSc

from dolfinx.mesh import (
	exterior_facet_indices,
	create_unit_square,
	locate_entities,
	meshtags,
)

from dolfinx.fem import (
	locate_dofs_topological,
	assemble_scalar,
	functionspace,
	dirichletbc,
	Constant,
	Function, 
	form
)

from ufl import (
	SpatialCoordinate,
	TrialFunction,
	TestFunction,
	FacetNormal,
	Measure,
	inner,
	grad,
	dot,
	dx,
	ds
)

def PlotPL(phl, path, prob, dim):
	mtx = np.load(path + prob + str(dim) + "D_" + phl["name"] + "_indi.npy")
	k = np.arange(1, mtx.shape[0] + 1)
	
	#plt.rcParams['text.usetex'] = True
	
	lb = r'$\mathcal{L}(r^k,s^k,l^k,m^k)$'
	fig, axs = plt.subplots(2, 4, figsize=(20, 8))
	axs[0, 0].set_title("Lagrangian functional")
	axs[0, 0].plot(k, mtx[:, 0], c = 'black', lw = 3, label = lb)
	axs[0, 0].set_xlabel(r'$k$')
	axs[0, 0].legend(fontsize = 15)
	axs[0, 0].grid()
	
	if prob == "Dir":
		title = "Dirichlet eigenvalue"
		lb = r'$\lambda(\Omega^k)$'
	elif prob == "Neu":
		title = "Neumann eigenvalue"
		lb = r'$\mu(\Omega^k)$'
	elif prob == "Rob":
		title = "Robin eigenvalue"
		lb = r'$\lambda_{1}(\Omega^k)$'
	axs[1, 0].set_title(title)
	axs[1, 0].plot(k, mtx[:, 7], c = 'black', lw = 3, label = lb)
	axs[1, 0].set_xlabel(r'$k$')
	axs[1, 0].legend(fontsize = 15)
	axs[1, 0].grid()
	
	axs[0, 1].set_title("Perturbation variable and Lag. multipliers")
	axs[0, 1].plot(k, mtx[:, 4], c = 'black', lw = 3, label = r'$|s^k|$')
	axs[0, 1].plot(k, mtx[:, 2], c = 'black', lw = 3, label = r'$|l^k|$', linestyle = 'dashed')
	axs[0, 1].plot(k, mtx[:, 3], c = 'gray', lw = 3, label = r'$|m^k|$', linestyle = 'dashed')
	axs[0, 1].set_xlabel(r'$k$')
	axs[0, 1].legend(fontsize = 15)
	axs[0, 1].grid()
	axs[0, 1].set_ylim([-0.1, 5.])
	
	axs[1, 1].set_title("Primal variable")
	axs[1, 1].plot(k, mtx[:, 1], c = 'black', lw = 3, label = r'$|r^k|$')
	axs[1, 1].set_xlabel(r'$k$')
	axs[1, 1].legend(fontsize = 15)
	axs[1, 1].grid()
	axs[1, 1].set_ylim([np.floor(np.min(mtx[:, 1])),np.ceil(np.max(mtx[:, 1]))])
	
	lb1 = r'$| \nabla_{r} \mathcal{L}(r^k,s^k,l^k,m^k) |$'
	lb2 = r'$\rho^{-1}|l^k - m^k|$'
	axs[0, 2].set_title("Optimality and Feasibility gaps")
	axs[0, 2].plot(k, mtx[:, 5], c = 'black', lw = 2, label = lb1)
	axs[0, 2].plot(k, mtx[:, 6], c = 'grey', lw = 2, label = lb2)
	axs[0, 2].set_xlabel(r'$k$')
	axs[0, 2].set_yscale("log")
	axs[0, 2].legend(fontsize = 15)
	axs[0, 2].grid()
	
	axs[1, 2].set_title("Volume")
	axs[1, 2].plot(k, np.full(k.shape, np.pi), c = 'gray', lw = 3, label = r'$\pi$')
	axs[1, 2].plot(k, mtx[:, 8], c = 'black', lw = 3, linestyle = 'dashed', label = r'$|\Omega^{k}|$')
	axs[1, 2].set_xlabel(r'$k$')
	axs[1, 2].legend(fontsize = 15)
	axs[1, 2].grid()
	
	lb = r'$| \pi-|\Omega^k| |$'
	axs[0, 3].set_title("Constraint error")
	axs[0, 3].plot(k, np.abs(np.pi-mtx[:, 8]), c = 'black', lw = 3, label = lb)
	axs[0, 3].legend(fontsize = 15)
	axs[0, 3].set_xlabel(r'$k$')
	axs[0, 3].set_yscale("log")
	axs[0, 3].grid()
	
	if prob == "Dir":
		title = "Dirichlet ratio"
		lb = r'$\lambda(\Omega^k) |\Omega^k|^{2/3}$'
	elif prob == "Neu":
		title = "Neumann ratio"
		lb = r'$\mu(\Omega^k) |\Omega^k|^{2/3}$'
	elif prob == "Rob":
		title = "Robin ratio"
		lb = r'$\lambda_{1}(\Omega^k) |\Omega^k|^{2/3}$'
	
	axs[1, 3].set_title(title)
	axs[1, 3].plot(k, mtx[:, 10], c = 'black', lw = 3, label =lb)
	axs[1, 3].set_xlabel(r'$k$')
	axs[1, 3].legend(fontsize = 15)
	axs[1, 3].grid()
	
	fig.tight_layout()
	#fig.savefig("images/" + name + ".png")
	plt.show()

def Plot3D(phl, path, prob, axis_lim = (-1.5, 1.5)):
	vxfc = np.load(path + prob + "3D_" + phl["name"] + "_vxfc.npy", allow_pickle=True)
	indi = np.load(path + prob + "3D_" + phl["name"] + "_indi.npy")
	N = vxfc.shape[0]-1
	plt.rcParams["font.family"] = "monospace"
	#plt.style.use('dark_background')
	fig = plt.figure(figsize = (16,10))
	fig.subplots_adjust(bottom = 0.1)
	fig.tight_layout()
	ax = fig.add_subplot(projection='3d')
	ax.set(xlim=axis_lim, ylim=axis_lim, zlim=axis_lim)
	ax.set_aspect('equal', 'box')
	P3D = Poly3DCollection([[vx for vx in facet] for facet in vxfc[0]], 
			edgecolors='k', facecolor = phl["colors"], linewidths = 2, alpha=1)
	path = ax.add_collection3d(P3D)
	ax.set_title(phl["name"], fontsize = 30)
	tx1 = ax.text2D(-0.5, 0.9, f'ratio = {indi[0, 10]:9.7f}', \
					size=18, transform=ax.transAxes) 
	tx2 = ax.text2D(-0.5, 0.8, f'volume = {indi[0, 8]:9.7f}', \
					size=18, transform=ax.transAxes)
	tx3 = ax.text2D(-0.5, 0.7, f'|gradient| = {indi[0, 5]:8.6f}', \
					size=18, transform=ax.transAxes)
	tx4 = ax.text2D(-0.5, 0.6, f'nbr_FEs = {indi[0, 9]:6.0f}', \
					size=18, transform=ax.transAxes)
	tx5 = ax.text2D(-0.5, 0.5, f'energy = {indi[0, 7]:10.7f}', \
					size=18, transform=ax.transAxes)
	
	ax.set_xlabel('x')
	ax.set_ylabel('y')
	ax.set_zlabel('z')
	ax_iter = fig.add_axes([0.20, 0.05, 0.70, 0.05])
	iterations = np.arange(N+1) 
	iter = Slider(
		ax_iter, "Iteration", 0, N,
		valinit = 0, valstep = iterations,
		color= "green"
	)
	iter.label.set_size(18)

	def update(value):
		k = iter.val
		path.set_verts([[vx for vx in facet] for facet in vxfc[k]])
		tx1.set_text(f'ratio = {indi[k, 10]:9.7f}')
		tx2.set_text(f'volume = {indi[k, 8]:9.7f}')
		tx3.set_text(f'|gradient| = {indi[k, 5]:8.6f}')
		tx4.set_text(f'nbr_FEs = {indi[k, 9]:6.0f}')
		tx5.set_text(f'energy = {indi[k, 7]:10.7f}')
		fig.canvas.draw_idle()

	iter.on_changed(update)

	plt.show()


class Save:
	def __init__(self, filename):
		self.filename = filename
		self.coor = []
		self.nxax = []
		self.indi = []
		self.vert = []
		self.pars = []
		self.vxfc = []
		self.eigv = []

	def save(self, obj):
		self.coor.append(np.hstack((obj.A, obj.b[:, np.newaxis])))
		x = np.hstack([obj.n_a, obj.n_b, obj.a_l])
		self.nxax.append(x)
		self.indi.append([
			obj.Lag, np.linalg.norm(x),
			abs(obj.par_l), abs(obj.par_u), abs(obj.par_z),
			obj.nr_d, abs(obj.par_l - obj.par_u)/obj.par_rho,
			obj.J, obj.volume, obj.nbr_elemts, obj.ratio
		])
		self.vxfc.append(obj.vsxfacet)
		self.vert.append(obj.vertices)
		self.pars.append([obj.par_u, obj.par_l, obj.par_z, obj.par_d])
		self.eigv.append(obj.eigv)
	
	def out(self, start_time):
		"""
		Save coordinates, indicators, vertices,
		parameters, and verticesXfacets
		"""
		with open(self.filename + "_ft.txt", "w") as file:
			file.write(str((time.time() - start_time)/60.))
		np.save(self.filename + '_coor', np.array(self.coor))
		np.save(self.filename + '_nxax', np.array(self.nxax))
		np.save(self.filename + '_indi', np.array(self.indi))
		np.save(self.filename + '_vert', np.array(self.vert))
		np.save(self.filename + '_pars', np.array(self.pars))
		np.save(self.filename + '_vxfc', np.array(self.vxfc, dtype = object))
		np.save(self.filename + '_eigv', np.array(self.eigv))


class Save2:
	def __init__(self, filename):
		self.filename = filename
		self.coor = []
		self.nxax = []
		self.indi = []
		self.vert = []
		self.vxfc = []

	def save(self, obj):
		self.coor.append(np.hstack((obj.A, obj.b[:, np.newaxis])))
		x = np.hstack([obj.n_a, obj.n_b, obj.a_l])
		self.nxax.append(x)
		self.indi.append([
			obj.cost, np.linalg.norm(x),
			obj.nr_d, obj.J, obj.volume, obj.nbr_elemts, obj.ratio
		])
		self.vxfc.append(obj.vsxfacet)
		self.vert.append(obj.vertices)
	
	def out(self, start_time):
		"""
		Save coordinates, indicators, vertices,
		and verticesXfacets
		"""
		with open(self.filename + "_ft.txt", "w") as file:
			file.write(str((time.time() - start_time)/60.))
		np.save(self.filename + '_coor', np.array(self.coor))
		np.save(self.filename + '_nxax', np.array(self.nxax))
		np.save(self.filename + '_indi', np.array(self.indi))
		np.save(self.filename + '_vert', np.array(self.vert))
		np.save(self.filename + '_vxfc', np.array(self.vxfc, dtype = object))

def see(i, obj, step = 0):
		"""
		Print the results
		"""
		results = {
			"i": f"{i:06.0f}",
			"L": f"{obj.Lag:010.6f}",
			"J": f"{obj.J:010.6f}",
			"R": f"{obj.ratio:010.6f}",
			"V": f"{obj.volume:010.6f}",
			"nD": f"{obj.nr_d:08.4f}",
			"FE": f"{obj.nbr_elemts:5.0f}",
			"h": f"{obj.h:06.4f}",
			"step": f"{step:08.4f}",
		}
		print(", ".join(f"{key} = {value}" for key, value in results.items()))

def see2(i, obj):
		"""
		Print the results
		"""
		results = {
			"i": f"{i:06.0f}",
			"C": f"{obj.cost:010.6f}",
			"J": f"{obj.J:010.6f}",
			"R": f"{obj.ratio:010.6f}",
			"V": f"{obj.volume:010.6f}",
			"nD": f"{obj.nr_d:08.4f}",
			"FE": f"{obj.nbr_elemts:5.0f}",
			"h": f"{obj.h:06.4f}",
		}
		print(", ".join(f"{key} = {value}" for key, value in results.items()))

def lagrangian(obj):
	"""
	Update the Lagrangian value
	"""
	obj.Lag = obj.J + \
		obj.par_l*(obj.volume - obj.fixed_volume - obj.par_z) + \
		obj.par_u*obj.par_z + \
		(obj.par_alp/2.)*obj.par_z**2 - \
		(obj.par_bet/2.)*(obj.par_l - obj.par_u)**2

def cost(obj):
	obj.cost = obj.J + obj.mltr*obj.volume 

def print0(string: str):
	"""Print on rank 0 only"""
	if MPI.COMM_WORLD.rank == 0:
		print(string)

def GetVertexList(p):
	"""
	Indices of vertices, with order
	"""
	n = len(p)
	v = [p[0][0], p[0][1]]
	l = v[1]
	flat = [True for i in range(n)]
	for i in range(1, n):
		for j in range(1, n):
			if flat[j]:
				x, y = p[j]
				if l == x and y != v[0]:
					l = y
					v.append(y)
					flat[j] = False
				elif l == y and x != v[0]:
					l = x
					v.append(x)
					flat[j] = False
	return v

def create_domain_3d(K, A, b, size_mesh, plot = False, write = False):
	"""
	Create a 3D polyhedral mesh using gmesh
	
	Parameters:
	
	K (integer):
	A (ndarray):
	b (ndarray):
	size_mesh (float):
	plot (bolean):
	
	Returns:
	
	
	"""
	C = 200.
	gmsh.initialize()
	gmsh.option.setNumber("General.Terminal", 0)
	
	# create a cylinder with tag = 1,...,K
	for k in range(1, K + 1):
		p, q = b[k-1]*A[k-1], -k*C*A[k-1]
		gmsh.model.occ.addCylinder(p[0], p[1], p[2], q[0], q[1], q[2], k*C, k)
	
	# intercets cylinders
	# tags = K+1, ..., 2K-1
	gmsh.model.occ.intersect([(3, 1)], [(3, 2)], K+1)
	for i in range(1, K-1):
		gmsh.model.occ.intersect([(3, K+i)], [(3, 2+i)], K+i+1)
	
	gmsh.model.occ.synchronize()
	
	# add name to the polyhedral, tag = 2K
	gmsh.model.addPhysicalGroup(3, [2*K-1], 2*K)
	gmsh.model.setPhysicalName(3, 2*K, "polyhedral")
	
	# add name to the boundary
	surfaces = gmsh.model.occ.getEntities(2)
	gmsh.model.addPhysicalGroup(2, [s[1] for s in surfaces], 3*K)
	gmsh.model.setPhysicalName(2, 3*K, "boundary")
	
	gmsh.option.setNumber("Mesh.CharacteristicLengthMin", size_mesh)
	gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size_mesh)
	#gmsh.model.mesh.setSize(gmsh.model.getEntities(0), size_mesh)
	#gmsh.model.mesh.setSize(([0, 3], [0, 4]) , size_mesh/2.)
	#gmsh.model.mesh.setSize(([0, 7], [0, 8]) , size_mesh/2.)
	#gmsh.model.mesh.setSize(([0, 1], [0, 2]) , size_mesh/2.)
	gmsh.model.mesh.generate(3)
	num_tetrahedrons = len(gmsh.model.mesh.getElementsByType(4)[0])
	
	if plot : gmsh.fltk.run() # Plot the mesh
	if write : gmsh.write("polyhedral3D.msh")
	
	domain, cell_tags, facet_tags = \
		gmshio.model_to_mesh(model = gmsh.model,
							comm = MPI.COMM_WORLD,
							rank = 0, # For parallel processes
							gdim = 3)
	
	marks =[(3*K, 1)]
	
	gmsh.clear()
	gmsh.finalize()
	
	return domain, facet_tags, marks, num_tetrahedrons

def create_domain_3d_basic(K, A, b, size_mesh, comm, plot = False):
	"""
	Create a 3D polyhedral mesh using gmesh
	
	Parameters:
	
	K (integer):
	A (ndarray):
	b (ndarray):
	size_mesh (float):
	plot (bolean):
	
	Returns:
	
	
	"""
	tol = 1e-16
	A[np.abs(A) < tol] = 0.0
	b[np.abs(b) < tol] = 0.0
	
	C = 200.
	gmsh.initialize()
	gmsh.option.setNumber("General.Terminal", 0)
	
	# create a cylinder with tag = 1,...,K
	for k in range(1, K + 1):
		p, q = b[k-1]*A[k-1], -C*A[k-1]
		gmsh.model.occ.addCylinder(p[0], p[1], p[2], q[0], q[1], q[2], k*C, k)
	
	# intercets cylinders
	# tags = K+1, ..., 2K-1
	gmsh.model.occ.intersect([(3, 1)], [(3, 2)], K+1)
	for i in range(1, K-1):
		gmsh.model.occ.intersect([(3, K+i)], [(3, 2+i)], K+i+1)
	
	gmsh.model.occ.synchronize()
	
	# add name to the polyhedral, tag = 2K
	gmsh.model.addPhysicalGroup(3, [2*K-1], 2*K)
	gmsh.model.setPhysicalName(3, 2*K, "polyhedral")
	
	# add name to the boundary
	surfaces = gmsh.model.occ.getEntities(2)
	gmsh.model.addPhysicalGroup(2, [s[1] for s in surfaces], 3*K)
	gmsh.model.setPhysicalName(2, 3*K, "boundary")
	
	gmsh.option.setNumber("Mesh.CharacteristicLengthMin", size_mesh)
	gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size_mesh)
	
	gmsh.model.mesh.generate(3)
	num_tetrahedrons = len(gmsh.model.mesh.getElementsByType(4)[0])
	
	facets = gmsh.model.occ.getEntities(2)
	
	facet_vertices = []
	just_vertices_idx = set()
	just_vertices = []
	
	for (dim, tag) in facets:
		edges = gmsh.model.getBoundary([(dim, tag)], oriented=False)
		pairs = []
		
		for edge_dim, edge_tag in edges:
			edge_vertices = gmsh.model.getBoundary([(edge_dim, edge_tag)], oriented=False)
			pair = []
			for v_dim, v_tag in edge_vertices: 
				pair.append(v_tag) # two times, two vertices
				just_vertices_idx.add(v_tag)
			pairs.append(pair)
		
		vertex_list = GetVertexList(pairs)
		
		vertices = []
		for v_tag in vertex_list:
			coords = gmsh.model.getValue(0, v_tag, [])
			vertices.append(coords)
		
		facet_vertices.append(vertices)
	
	for jv_idx in just_vertices_idx:
		just_vertices.append(gmsh.model.getValue(0, jv_idx, []))
	
	just_vertices = np.array(just_vertices)
	
	if plot : gmsh.fltk.run()
	
	domain, cell_tags, facet_tags = \
		gmshio.model_to_mesh(model = gmsh.model,
							comm = comm,
							rank = 0, # For parallel processes
							gdim = 3)
	
	marks =[(3*K, 1)]
	
	gmsh.clear()
	gmsh.finalize()
	
	return domain, facet_tags, marks, num_tetrahedrons, facet_vertices, just_vertices

def normalize(A, b):
	"""
	This function normalizes A and b such that each
	row of A has 2-norm iquals to 1. 
	"""
	normA = np.linalg.norm(A, ord = 2, axis = 1)
	return A/normA[:,None], b/normA

def reorder_facets(A, b, K, vxf):
	"""
	Rerorder the vertices-by-facet list
	given by the create_domain_3d_basic function.
	The result is used to assign colors to the facets.
	"""
	newvxf = []
	for i in range(K):
		for j in range(K):
			s = 0.
			for v in vxf[j]:
				s = s + np.abs(np.inner(A[i], v) - b[i])
			if s < 0.0000001:
				newvxf.append(vxf[j])
				break
	return newvxf

def get_mesh_size(vol, N):
	return ((vol*6.*np.sqrt(2))**(1./3.))/N

def get_idx_mrk(facet_tags, marks):
	idx = []
	mrk = []
	for (i, mk) in marks:
		fti = facet_tags.find(i)
		mrk = np.hstack((mrk, np.full_like(fti, mk)))
		idx = np.hstack((idx, fti))
	idx = idx.astype(np.int32) 
	mrk = mrk.astype(np.int32)
	return idx, mrk

def ratio(eigenvalue: float,
			 measure: float,
			 dimension: int) -> float:
	return eigenvalue*(measure**(2./dimension))

def nor_to_ang_3d(A):
	"""
	conversion to angles alpha, beta
	"""
	r = np.sqrt(A[:, 0]**2 + A[:, 1]**2)
	return np.arctan2(A[:, 1], A[:, 0]), np.arctan2(r, A[:,2])

class dist_sigmoid:
	
	def __init__(self, min_a, max_a):
		self.min = min_a
		self.max = max_a
		self.sig = None
		
	def l_to_a(self, l):
		self.sig = expit(l)
		return self.min + (self.max - self.min)*self.sig
		
	def a_to_l(self, a):
		l = np.log((a - self.min)/(self.max - a))
		self.sig = expit(l)
		return l
		
	def da(self):
		return (self.max - self.min)*self.sig*(1. - self.sig)
	
def ang_to_nor_3d(alpha, beta):
	"""
	conversion to normal vectors
	"""
	A = (np.cos(alpha)*np.sin(beta), np.sin(alpha)*np.sin(beta), np.cos(beta))
	return np.column_stack(A)

def evalf(formula):
	return assemble_scalar(form(formula))

def tags_facets(domain, K, A, b, dim):
	#print(A, b, K)
	# Each fk function must accept the set of all nodes x
	# and return true or false for each element of x 
	facets = []
	for k in range(K):
		fk=lambda x,j=k: np.isclose(np.sum(x[:dim]*A[j][:,None], axis = 0)-b[j],0.)
		facets.append((k+1, fk)) # (marker, locator)
	return facets

def marked_facets(domain, allfacets, dim):
	facet_indices, facet_markers = [], []
	for (marker, locator) in allfacets:
		facets = locate_entities(domain, dim-1, locator)
		facet_indices.append(facets)
		facet_markers.append(np.full_like(facets, marker))
	facet_indices = np.hstack(facet_indices).astype(np.int32)
	facet_markers = np.hstack(facet_markers).astype(np.int32)
	sorted_facets = np.argsort(facet_indices)
	facet_tag = meshtags(domain, dim-1,
			facet_indices[sorted_facets],
			facet_markers[sorted_facets])
	
	return facet_tag

def ds_x_facet(domain, K, A, b, dim):
	allfacets = tags_facets(domain, K, A, b, dim)
	facet_tag = marked_facets(domain, allfacets, dim)
	return Measure("ds", domain = domain, subdomain_data = facet_tag)

def grad_fun(f, K, x, dss, dim):
	ga=np.array([evalf(f*dss(k+1)) for k in range(K)])
	gn=np.array([[evalf(f*x[i]*dss(k+1)) for i in range(dim)] for k in range(K)])
	return ga, gn

def constant(domain, value):
	return Constant(domain, default_scalar_type(value))

def Dn_3d(alpha, beta):
	"""
	derivatives of the normal vector
	"""
	sa, ca = np.sin(alpha), np.cos(alpha)
	sb, cb = np.sin(beta), np.cos(beta)
	va = np.column_stack((-sa*sb, ca*sb, np.full_like(sa, 0.)))
	vb = np.column_stack((ca*cb, sa*cb, -sb))
	return va, vb

def boundary_all(V, domain, dim):
	domain.topology.create_connectivity(dim-1, dim)
	boundary_facets = exterior_facet_indices(domain.topology)
	bc = dirichletbc(default_scalar_type(0.), \
			locate_dofs_topological(V, dim-1, boundary_facets), V)
	return [bc]

def EPS_get_spectrum(EPS, V):
	"""Retrieve eigenvalues and eigenfunctions from SLEPc EPS object.
	Parameters
	----------
	EPS
	   The SLEPc solver
	mpc
	   The multipoint constraint

	Returns
	-------
		Tuple consisting of: List of complex converted eigenvalues,
		 lists of converted eigenvectors (real part) and (imaginary part)
	"""
	# Get results in lists
	eigval = [EPS.getEigenvalue(i) for i in range(EPS.getConverged())]
	eigvec_r = list()
	eigvec_i = list()
	for i in range(EPS.getConverged()):
		vr = Function(V)
		vi = Function(V)

		EPS.getEigenvector(i, vr.x.petsc_vec, vi.x.petsc_vec)
		eigvec_r.append(vr)
		eigvec_i.append(vi)  # Sort by increasing real parts
	idx = np.argsort(np.real(np.array(eigval)), axis=0)
	eigval = [eigval[i] for i in idx]
	eigvec_r = [eigvec_r[i] for i in idx]
	eigvec_i = [eigvec_i[i] for i in idx]
	return (eigval, eigvec_r, eigvec_i)

def solve_GEP_shiftinvert(
		A: PETSc.Mat,  # type: ignore
		B: PETSc.Mat,  # type: ignore
		problem_type: SLEPc.EPS.ProblemType = SLEPc.EPS.ProblemType.GNHEP,
		solver: SLEPc.EPS.Type = SLEPc.EPS.Type.KRYLOVSCHUR,
		nev: int = 10,
		tol: float = 1e-7,
		max_it: int = 10,
		target: float = 0.0,
		shift: float = 0.0,
		comm: MPI.Intracomm = MPI.COMM_WORLD,
	) -> SLEPc.EPS:
	
	# Build an Eigenvalue Problem Solver object
	EPS = SLEPc.EPS()
	EPS.create(comm=comm)
	EPS.setOperators(A, B)
	EPS.setProblemType(problem_type)
	# set the number of eigenvalues requested
	EPS.setDimensions(nev=nev)
	# Set solver
	EPS.setType(solver)
	# set eigenvalues of interest
	EPS.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
	EPS.setTarget(target)  # sorting
	# set tolerance and max iterations
	EPS.setTolerances(tol=tol, max_it=max_it)
	
	ST = EPS.getST()
	ST.setType(SLEPc.ST.Type.SINVERT)
	ST.setShift(shift)
	EPS.setST(ST)	
	EPS.setFromOptions()
	EPS.solve()
	
	return EPS

def eigen_prob(space, bcs, comm, rcoef = None, nbr_ev = 4):
	"""
	Function to solve the Dirichlet eigenvalue problem

	Parameters
	----------
	nbr_ev
		Number of requested eigenvalues. The default is 4.
	"""
	u, v = TrialFunction(space), TestFunction(space) 
	a = inner(grad(u), grad(v))*dx
	if rcoef:
		a += rcoef*u*v*ds
	b = inner(u, v)*dx
	mass_form = form(a)
	stiffness_form = form(b)

	tol = float(5e2 * np.finfo(default_scalar_type).resolution)
	A = assemble_matrix(mass_form, bcs = bcs, diagonal = 1e2)
	A.assemble()
	B = assemble_matrix(stiffness_form, bcs = bcs, diagonal = 1e-2)
	B.assemble()
	EPS = solve_GEP_shiftinvert(
		A,
		B,
		problem_type = SLEPc.EPS.ProblemType.GHEP,
		solver = SLEPc.EPS.Type.KRYLOVSCHUR,
		nev = nbr_ev,
		tol = tol,
		max_it = 10,
		target = 1.5,
		shift = 1.5,
		comm = comm,
	)
	(eigval, eigvec_r, eigvec_i) = EPS_get_spectrum(EPS, space)
	for i in range(len(eigval)):
		eigvec_r[i].x.scatter_forward()
		eigvec_i[i].x.scatter_forward()
	
	return eigvec_r, eigval 

def print_exact_dir_eigenvalues(N):
	L = [1, 1]
	ev_x = [(n * np.pi / L[0]) ** 2 for n in range(1, N + 1)]
	ev_y = [(n * np.pi / L[1]) ** 2 for n in range(1, N + 1)]
	ev_ex = np.sort([r + q for r in ev_x for q in ev_y])
	ev_ex = ev_ex[0:N]
	print0(f"Exact eigenvalues (repeated with multiplicity):\n {np.around(ev_ex,decimals=2)}")

def print_exact_neu_eigenvalues(N):
	L = [1, 1]
	ev_x = [(n * np.pi / L[0]) ** 2 for n in range(0, N)]
	ev_y = [(n * np.pi / L[1]) ** 2 for n in range(0, N)]
	ev_ex = np.sort([r + q for r in ev_x for q in ev_y])
	ev_ex = ev_ex[0:N]
	print0(f"Exact eigenvalues (repeated with multiplicity):\n {np.around(ev_ex,decimals=2)}")

def test_dir_eigen_prob():
	comm = MPI.COMM_WORLD
	N = 200
	domain = create_unit_square(comm, N, N)
	space = functionspace(domain, ("Lagrange", 1))
	bcs = boundary_all(space, domain, 2)
	eigvec_r, eigval = eigen_prob(space, bcs, comm, nbr_ev = 10)
	print0(f"Computed eigenvalues:\n {np.around(eigval, decimals = 2)}")
	print_exact_dir_eigenvalues(10)

def test_neu_eigen_prob():
	comm = MPI.COMM_WORLD
	N = 200
	domain = create_unit_square(comm, N, N)
	space = functionspace(domain, ("Lagrange", 1))
	eigvec_r, eigval = eigen_prob(space, [], comm, nbr_ev = 10)
	print0(f"Computed eigenvalues:\n {np.around(eigval, decimals = 2)}")
	print_exact_neu_eigenvalues(10)


class EigenMultiplier:
	"""
	Here the cost functional is given by
		J(Omega) + multiplier*Vol(Omega)
	"""

	def __init__(self, type_prob, phl, N, multiplier, path):
		self.type = type_prob
		if type_prob == "Rob":
			self.rcoef = 1.
		self.dimension = 3
		self.phl = phl
		self.filename = path + type_prob + "3D_" + phl["name"]
		self.K = phl["K"]
		self.mltr = multiplier
		
		self.A, self.b = normalize(np.array(phl["A"]), np.array(phl["b"]))
		
		self.N = N
		self.h = get_mesh_size(3.731, self.N)
		
		self.comm = MPI.COMM_WORLD
		self.domain, facet_tags, marks, self.nbr_elemts, self.vsxfacet, self.vertices = \
			create_domain_3d_basic(self.K, self.A, self.b, self.h, self.comm)
		
		self.vsxfacet = reorder_facets(self.A, self.b, self.K, self.vsxfacet)
		self.idx, self.mrk = get_idx_mrk(facet_tags, marks)
		self.volume = ConvexHull(self.vertices).volume
		
		self.u, self.J = None, None
		self.SolvePDE()
		self.ratio = ratio(self.J, self.volume, self.dimension)
		self.n_a, self.n_b = nor_to_ang_3d(self.A)
		amin = 0.1
		amax = 2.0
		self.dist = dist_sigmoid(min_a = amin, max_a = amax)
		self.a_l = self.dist.a_to_l(self.b)
		
		# derivatives components
		self.dn_a = None
		self.dn_b = None
		self.da_l = None
		self.nr_d = None # norm of the derivative
		# variable to save the cost value
		self.cost = None
	
	def Update(self):
		self.A = ang_to_nor_3d(self.n_a, self.n_b)
		self.b = self.dist.l_to_a(self.a_l)
		self.comm = MPI.COMM_WORLD
		self.domain, facet_tags, marks, self.nbr_elemts, self.vsxfacet, self.vertices = \
			create_domain_3d_basic(self.K, self.A, self.b, self.h, self.comm)
		self.vsxfacet = reorder_facets(self.A, self.b, self.K, self.vsxfacet)
		self.idx, self.mrk = get_idx_mrk(facet_tags, marks)
		self.volume = ConvexHull(self.vertices).volume
		
		self.SolvePDE()
		self.ratio = ratio(self.J, self.volume, self.dimension)
		self.h = get_mesh_size(self.volume, self.N)

	def Derivative(self):
		n = FacetNormal(self.domain)
		x = SpatialCoordinate(self.domain)
		dsf = ds_x_facet(
			self.domain,
			self.K, self.A, self.b,
			self.dimension
		)
		
		f1 = constant(self.domain, 1.)
		ga_1, gn_1 = grad_fun(f1, self.K, x, dsf, self.dimension)
		
		if self.type == "Dir":
			fu = -dot(grad(self.u), n)**2
		elif self.type == "Neu":
			fu = dot(grad(self.u), grad(self.u)) - self.J*(self.u**2)
		elif self.type == "Rob":
			fu = dot(grad(self.u), grad(self.u)) - (self.J + 2.*(self.rcoef**2))*(self.u**2)
		
		ga_u, gn_u = grad_fun(fu, self.K, x, dsf, self.dimension)
		
		da = ga_u + self.mltr*ga_1
		dn = -(gn_u + self.mltr*gn_1) 
		va, vb = Dn_3d(self.n_a, self.n_b)
			
		self.dn_a = np.sum(va*dn, axis = 1)
		self.dn_b = np.sum(vb*dn, axis = 1)
		self.da_l = self.dist.da()*da
		self.nr_d = np.linalg.norm(np.hstack((self.dn_a, self.dn_b, self.da_l)))

	def SolvePDE(self):
		"""
		Update the solution and eigenvalue
		"""
		space = functionspace(self.domain, ("Lagrange", 1))
		if self.type == "Dir":
			bcs = boundary_all(space, self.domain, self.dimension)
			eigvec_r, eigval = eigen_prob(space, bcs, self.comm)
			self.u, self.J = eigvec_r[0], eigval[0]
		elif self.type == "Neu":
			eigvec_r, eigval = eigen_prob(space, [], self.comm)
			#print(eigval)
			self.u, self.J = eigvec_r[1], eigval[1]
		elif self.type == "Rob":
			eigvec_r, eigval = eigen_prob(space, [], self.comm, rcoef = self.rcoef)
			self.u, self.J = eigvec_r[0], eigval[0]
		
		norm_L2 = np.sqrt(evalf(inner(self.u, self.u)*dx))
		self.u.x.array[:] /= norm_L2

def Run3DMultiplier(pl, iterations):
	sv = Save2(pl.filename)
	alpha = 0.1
	eta, gamma, sigma = 0.05, 0.5, 0.01
	grad_tol, var_tol = 1e-1, 1e-4
	pl.Derivative()
	cost(pl)
	see2(0, pl)
	sv.save(pl)
	start_time = time.time()
	C = []
	for i in range(1, iterations + 1):
		C.append(pl.cost)

		if i > 20 and np.var(C[-10:]) < var_tol and pl.nr_d < grad_tol :
			break

		pl.n_a = pl.n_a - alpha*pl.dn_a
		pl.n_b = pl.n_b - alpha*pl.dn_b
		pl.a_l = pl.a_l - alpha*pl.da_l
		
		pl.Update()
		pl.Derivative()
		cost(pl)
		see2(i, pl)
		sv.save(pl)

		if pl.cost < C[-1]:
			alpha *= (1.+ eta)
		else :
			alpha *= gamma

		alpha *= (1. + np.random.normal(0, sigma))
	
	sv.out(start_time)


class Eigen:
	
	def __init__(self, type_prob, phl, N, eta, path, rcoef = 1.):
		"""
		Parameters
		----------
		type_prob : "Dir" or "Neu"
		phl:
		"""
		self.type = type_prob
		self.dimension = 3
		self.phl = phl
		self.filename = path + type_prob + "3D_" + phl["name"]
		self.K = phl["K"]
		
		if self.type == "Rob":
			self.rcoef = rcoef

		self.A, self.b = normalize(np.array(phl["A"]), np.array(phl["b"]))
		
		self.N = N
		self.fixed_volume = np.pi
		self.h = get_mesh_size(3.731, self.N)
		
		self.comm = MPI.COMM_WORLD
		self.domain, facet_tags, marks, self.nbr_elemts, self.vsxfacet, self.vertices = \
			create_domain_3d_basic(self.K, self.A, self.b, self.h, self.comm)
		
		self.vsxfacet = reorder_facets(self.A, self.b, self.K, self.vsxfacet)
		self.idx, self.mrk = get_idx_mrk(facet_tags, marks)
		self.volume = ConvexHull(self.vertices).volume
		
		self.u, self.J, self.eigv = None, None, None
		self.SolvePDE()
		self.ratio = ratio(self.J, self.volume, self.dimension)
		self.n_a, self.n_b = nor_to_ang_3d(self.A)
		amin = 0.1
		amax = 2.0
		self.dist = dist_sigmoid(min_a = amin, max_a = amax)
		self.a_l = self.dist.a_to_l(self.b)
		
		self.dn_a = None
		self.dn_b = None
		self.da_l = None
		self.nr_d = None # norm of the derivative
		# method parameters
		self.par_l = 0.
		self.par_u = 0.
		self.par_z = 0.
		self.par_d = 0.5
		# whitout change
		if type_prob == "Dir" or type_prob == "Rob":
			self.par_alp = 2000.0
			self.par_bet = 0.5
			self.par_eta = eta
		elif type_prob == "Neu":
			self.par_alp = -2000.
			self.par_bet = -0.5
			self.par_eta = -eta
		self.par_rho = self.par_alp/(1. + self.par_alp*self.par_bet)
		self.par_r = 0.999
		self.par_d = 0.5
		self.Lag = None
	
	def Update(self):
		self.A = ang_to_nor_3d(self.n_a, self.n_b)
		self.b = self.dist.l_to_a(self.a_l)
		self.comm = MPI.COMM_WORLD
		self.domain, facet_tags, marks, self.nbr_elemts, self.vsxfacet, self.vertices = \
			create_domain_3d_basic(self.K, self.A, self.b, self.h, self.comm)
		self.vsxfacet = reorder_facets(self.A, self.b, self.K, self.vsxfacet)
		self.idx, self.mrk = get_idx_mrk(facet_tags, marks)
		self.volume = ConvexHull(self.vertices).volume
		
		self.SolvePDE()
		self.ratio = ratio(self.J, self.volume, self.dimension)
		self.h = get_mesh_size(self.volume, self.N)
		
	def Derivative(self):
		n = FacetNormal(self.domain)
		x = SpatialCoordinate(self.domain)
		dsf = ds_x_facet(
			self.domain,
			self.K, self.A, self.b,
			self.dimension
		)
		
		f1 = constant(self.domain, 1.)
		ga_1, gn_1 = grad_fun(f1, self.K, x, dsf, self.dimension)
		
		if self.type == "Dir":
			fu = dot(grad(self.u), n)**2
			#fu = dot(grad(self.u), grad(self.u))
		elif self.type == "Neu":
			fu = self.J*(self.u**2) - dot(grad(self.u), grad(self.u))
		elif self.type == "Rob":
			fu = (self.J + 2.*(self.rcoef**2))*(self.u**2) - dot(grad(self.u), grad(self.u))
		
		ga_u, gn_u = grad_fun(fu, self.K, x, dsf, self.dimension)
		
		da = ga_u - self.par_l*ga_1
		dn = self.par_l*gn_1 - gn_u
		va, vb = Dn_3d(self.n_a, self.n_b)
			
		self.dn_a = np.sum(va*dn, axis = 1)
		self.dn_b = np.sum(vb*dn, axis = 1)
		self.da_l = self.dist.da()*da
		self.nr_d = np.linalg.norm(np.hstack((self.dn_a, self.dn_b, self.da_l)))
		
	def SolvePDE(self):
		"""
		Update the solution and eigenvalue
		"""
		space = functionspace(self.domain, ("Lagrange", 1))
		if self.type == "Dir":
			bcs = boundary_all(space, self.domain, self.dimension)
			eigvec_r, eigvals = eigen_prob(space, bcs, self.comm)
			self.u, self.J = eigvec_r[0], eigvals[0].real
		elif self.type == "Neu":
			eigvec_r, eigvals = eigen_prob(space, [], self.comm)
			self.u, self.J = eigvec_r[1], eigvals[1].real
		elif self.type == "Rob":
			eigvec_r, eigvals = eigen_prob(space, [], self.comm, rcoef = self.rcoef)
			self.u, self.J = eigvec_r[0], eigvals[0].real
		
		self.eigv = eigvals[:4]
		norm_L2 = np.sqrt(evalf(inner(self.u, self.u)*dx))
		self.u.x.array[:] /= norm_L2


def Run3D(pl, iterations):
	sv = Save(pl.filename)

	pl.Derivative()
	lagrangian(pl)
	see(0, pl)
	sv.save(pl)
	start_time = time.time()
	for i in range(1, iterations + 1):
		
		pl.n_a = pl.n_a + pl.dn_a/pl.par_eta
		pl.n_b = pl.n_b + pl.dn_b/pl.par_eta
		pl.a_l = pl.a_l + pl.da_l/pl.par_eta
		
		pl.Update()
		
		ftr = pl.par_d/((pl.par_l - pl.par_u)**2 + 1.)
		pl.par_u = pl.par_u + ftr*(pl.par_l - pl.par_u) 
		pl.par_l = pl.par_u + pl.par_rho*(pl.volume - pl.fixed_volume)
		pl.par_z = (pl.par_l - pl.par_u)/pl.par_alp
		pl.par_d = pl.par_r*pl.par_d
		
		pl.Derivative()
		lagrangian(pl)
		see(i, pl)
		sv.save(pl)
	
	sv.out(start_time)

def Run3DV1(pl):
	sv = Save(pl.filename)

	pl.Derivative()
	lagrangian(pl)
	see(0, pl)
	sv.save(pl)
	start_time = time.time()
	
	#ll = [2000, 2000, -1]
	ll = [500, 400, 300, 200, 100, -1]
	
	iterations = sum(ll) + 1
	j = 0
	ITER = ll[0]
	
	for i in range(1, iterations + 1):
		
		pl.n_a = pl.n_a + pl.dn_a/pl.par_eta
		pl.n_b = pl.n_b + pl.dn_b/pl.par_eta
		pl.a_l = pl.a_l + pl.da_l/pl.par_eta
		
		pl.Update()
		
		ftr = pl.par_d/((pl.par_l - pl.par_u)**2 + 1.)
		pl.par_u = pl.par_u + ftr*(pl.par_l - pl.par_u) 
		pl.par_l = pl.par_u + pl.par_rho*(pl.volume - pl.fixed_volume)
		pl.par_z = (pl.par_l - pl.par_u)/pl.par_alp
		pl.par_d = pl.par_r*pl.par_d
		
		pl.Derivative()
		lagrangian(pl)
		see(i, pl, pl.par_eta)
		sv.save(pl)

		if i == ITER:
			pl.par_eta += 25.0
			pl.N += 15.5
			if i > 500:
				pl.N += 1
			j += 1
			ITER += ll[j]

	sv.out(start_time)


def get_vertices(A, b, vertices):
	return np.array([np.linalg.solve(A[idxs], b[idxs]) for idxs in vertices])

def plot_polyhedral(phl):
	print("Name:", phl["name"])
	A = np.array(phl["A"])
	b = np.array(phl["b"])
	vertices = np.array(phl["vertices"])
	vol = ConvexHull(get_vertices(A, b, vertices)).volume
	print("Volume =", vol)
	K = phl["K"]
	A, b = normalize(A, b)
	domain, facet_tags, marks, num_tetrahedrons = create_domain_3d(K, A, b, 0.25, True, False)

def create_domain_3d_index_vert(K, A, b, size_mesh, plot = False):
	"""
	Create a 3D polyhedral mesh using gmesh
	
	Parameters:
	
	K (integer):
	A (ndarray):
	b (ndarray):
	size_mesh (float):
	plot (bolean):
	
	Returns:
	
	
	"""
	C = 100.
	gmsh.initialize()
	gmsh.option.setNumber("General.Terminal", 0)
	
	# create a cylinder with tag = 1,...,K
	for k in range(1, K + 1):
		p, q = b[k-1]*A[k-1], -k*C*A[k-1]
		gmsh.model.occ.addCylinder(p[0], p[1], p[2], q[0], q[1], q[2], k*C, k)
	
	# intercets cylinders
	# tags = K+1, ..., 2K-1
	gmsh.model.occ.intersect([(3, 1)], [(3, 2)], K+1)
	for i in range(1, K-1):
		gmsh.model.occ.intersect([(3, K+i)], [(3, 2+i)], K+i+1)
	
	gmsh.model.occ.synchronize()
	
	# add name to the polyhedral, tag = 2K
	gmsh.model.addPhysicalGroup(3, [2*K-1], 2*K)
	gmsh.model.setPhysicalName(3, 2*K, "polyhedral")
	
	# add name to the boundary
	surfaces = gmsh.model.occ.getEntities(2)
	gmsh.model.addPhysicalGroup(2, [s[1] for s in surfaces], 3*K)
	gmsh.model.setPhysicalName(2, 3*K, "boundary")
	
	gmsh.option.setNumber("Mesh.CharacteristicLengthMin", size_mesh)
	gmsh.option.setNumber("Mesh.CharacteristicLengthMax", size_mesh)
	
	gmsh.model.mesh.generate(3)
	num_tetrahedrons = len(gmsh.model.mesh.getElementsByType(4)[0])
	
	facets = gmsh.model.occ.getEntities(2)
	
	facet_vertices_idx = []
	just_vertices_idx = set()
	just_vertices = []
	
	for (dim, tag) in facets:
		edges = gmsh.model.getBoundary([(dim, tag)], oriented=False)
		pairs = []
		
		for edge_dim, edge_tag in edges:
			edge_vertices = gmsh.model.getBoundary([(edge_dim, edge_tag)], oriented=False)
			pair = []
			for v_dim, v_tag in edge_vertices: 
				pair.append(v_tag-1) # two times, two vertices
				just_vertices_idx.add(v_tag)
			pairs.append(pair)
		
		facet_vertices_idx.append(GetVertexList(pairs))
	
	for jv_idx in just_vertices_idx:
		coor_vert = gmsh.model.getValue(0, jv_idx, [])
		just_vertices.append([jv_idx-1, coor_vert])
	
	if plot : gmsh.fltk.run()
	
	domain, cell_tags, facet_tags = \
		gmshio.model_to_mesh(model = gmsh.model,
							comm = MPI.COMM_WORLD,
							rank = 0, # For parallel processes
							gdim = 3)
	
	marks =[(3*K, 1)]
	
	gmsh.clear()
	gmsh.finalize()
	
	return domain, facet_tags, marks, num_tetrahedrons, facet_vertices_idx, just_vertices

def reorder_facets2(A, b, K, face_idx_vert, idx_vert):
	"""
	Rerorder the vertices-by-facet list
	given by the create_domain_3d_basic function.
	The result is used to assign colors to the facets.
	"""
	newvxf = []
	for i in range(K):
		for j in range(K):
			s = 0.
			N = len(face_idx_vert[j])
			for n in range(N):
				v = idx_vert[face_idx_vert[j][n]][1]
				s = s + np.abs(np.inner(A[i], v) - b[i])
			if s < 0.0000001:
				newvxf.append(face_idx_vert[j])
				break
	return newvxf

def RotationMatrix(M, N):
	"""
	M and N are unit normal vectors
	Return the rotation matrix given in
	https://stackoverflow.com/questions/9423621/3d-rotations-of-a-plane
	"""
	I = np.inner(M, N)
	if I == 1. : 
		return np.identity(3)
	elif I == -1. :
		return np.array([[1., 0., 0.],[0., -1., 0.], [0., -1., 0.]])
	else :
		C = np.cross(M, N)
		if np.linalg.norm(C) > 0.:
			C = C/np.linalg.norm(C)
		s = np.sqrt(1. - I**2)
		t = 1. - I
		x = C[0]
		y = C[1]
		z = C[2]
		mtx = np.array([[x*x*t + I, x*y*t - z*s, x*z*t + y*s], \
						[y*x*t + z*s, y*y*t + I, y*z*t - x*s], \
						[z*x*t - y*s, z*y*t + x*s, z*z*t + I]])
		return mtx

def Get2Dvertices(n, vertices_x_face):
	"""
	n is the unit normal vector to the face.
	vertices_x_face is a nvx3 array, where
	nv is the number of vertices on the face.
	new_vertices is a nvx2 array.
	"""
	mtx = RotationMatrix(n, np.array([0., 0., 1.]))
	new_vertices = np.dot(mtx, np.transpose(vertices_x_face))
	new_vertices = np.transpose(new_vertices[:2]) 
	return new_vertices

def ThirdVertex(V):
	"""
	V = [v1, v2]
	return (v1+v2)/2 + ortogonal(v2-v1)
	"""
	BminusA = [V[1][0] - V[0][0], V[1][1] - V[0][1]] 
	v0 = .5*(V[0][0] + V[1][0]) - BminusA[1]
	v1 = .5*(V[0][1] + V[1][1]) + BminusA[0]
	return [v0, v1]

def GetAffineTransformation(Vini, Vend):
	"""
	# Pure Tranlation
	Vini = np.array([[1, 2, 3.], [1, 3, 2]])
	Vend = np.array([[0, 1., 2], [3, 5., 4.]])
	# Pure Scale
	Vini = np.array([[1, 2, 3.], [1, 3, 2]])
	Vend = np.array([[2, 4., 6], [3, 9., 6.]])
	A, b = GetAffineTransformation(Vini, Vend)
	print(A, b)
	"""
	vc_ones = np.ones(3) 
	
	A01 = np.linalg.det(np.array([Vini[0], Vend[0], vc_ones]))
	A11 = np.linalg.det(np.array([Vini[0], Vend[1], vc_ones]))
	A00 = np.linalg.det(np.array([Vend[0], Vini[1], vc_ones]))
	A10 = np.linalg.det(np.array([Vend[1], Vini[1], vc_ones]))
	
	b0 = np.linalg.det(np.array([Vini[0], Vini[1], Vend[0]]))
	b1 = np.linalg.det(np.array([Vini[0], Vini[1], Vend[1]]))
	mu = np.linalg.det(np.array([Vini[0], Vini[1], vc_ones]))
	
	A = np.array([[A00, A01], [A10, A11]])/mu
	b = np.array([b0, b1])/mu
	
	return A, b

def GetAffTransOfEdges(V, newV):
	"""
	V = [[0., 0.], [0., 1.]]
	newV = [[-1., 0.], [-2., 0.]]
	A, b = GetAffTransOfEdges(V, newV)
	print(A, b)
	"""
	Vc = ThirdVertex(V)
	Vini = [[V[0][0], V[1][0], Vc[0]], [V[0][1], V[1][1], Vc[1]]]
	newVc = ThirdVertex(newV)
	Vend = [[newV[0][0], newV[1][0], newVc[0]], [newV[0][1], newV[1][1], newVc[1]]]
	A, b = GetAffineTransformation(Vini, Vend)
	return A, b

def CreateNetV2(path, phl, k0, data, lw, xlim, ylim, theta, ax):
	bwcls = ['#f0f0f0','#d9d9d9','#bdbdbd','#969696','#737373','#525252','#252525']
	bwcls = ['#eff3ff','#3182bd','#c6dbef','#6baed6', '#9ecae1','#08519c']
	bwcls = 3*bwcls
	
	rm = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
	coor = np.load(path + "Dir3D_" + phl["name"] + "_coor.npy")
	A, b = coor[-1][:,:-1], coor[-1][:,-1]
	K = phl["K"]
	size_mesh = 0.1
	phl["colors"] = bwcls[:K]
	domain, facet_tags, marks, num_tetrahedrons, \
	facet_vertices_idx, just_vertices = \
	create_domain_3d_index_vert(K, A, b, 0.25)
	
	print("index : vertex")
	for jv in just_vertices:
		print(jv[0],":",jv[1])
	
	print("faces:")
	for fv in facet_vertices_idx:
		print(fv)
	
	facet_vertices_idx = reorder_facets2(A, b, K, facet_vertices_idx, just_vertices)
	
	print("reorder faces:")
	for k, fv in zip(range(K), facet_vertices_idx):
		print(k,":",fv)
	
	n = len(just_vertices)
	new_vertices = []
	
	for k in range(K):
		vs_idx = facet_vertices_idx[k]
		vs = []
		
		for i in vs_idx:
			vs.append(just_vertices[i][1])
		
		# new vertices by face (2D vertices)
		new_vs = Get2Dvertices(A[k], np.array(vs))
		new_vertices.append(new_vs)
	
	new_vertices[k0] = (rm.dot(new_vertices[k0].T)).T
	p0 = Polygon(new_vertices[k0], facecolor = phl["colors"][k0], ec="k", lw = lw, alpha = 0.8)
	ax.add_patch(p0)
	
	for i in range(len(data)):
		f1, f0 = data[i][0], data[i][1] 
		R, s = GetAffTransOfEdges(new_vertices[f1[0]][f1[1]], new_vertices[f0[0]][f0[1]]) 
		new_vertices[f1[0]] = (R.dot(new_vertices[f1[0]].T)+s[:,np.newaxis]).T
		ax.add_patch(Polygon(new_vertices[f1[0]], facecolor = phl["colors"][f1[0]], ec="k", lw = lw, alpha = 0.8))
		
	ax.set_xlim(xlim)
	ax.set_ylim(ylim)
	ax.set_aspect('equal')
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_axis_off()



# Verification tests
# test_dir_eigen_prob()
# test_neu_eigen_prob()

# Preliminar test
# from polyhd import tetrahedron04
# plot_polyhedral(tetrahedron04)

# from polyhd import cube14, cube13, cube12B, cube11C, cube10D, tetrahedron07

#from polyhd import tetrahedron04


# 8 facets
# cd /home/josue/Desktop/MisTrabajos/eigen/code
# conda activate fenicsx-env
# python eigen.py

from polyhd import tetrahedron04, tetrahedron05, tetrahedron06, tetrahedron07, cube08A, cube09B, cube10D, cube11C, cube12B, cube13, cube14

#Plot3D(tetrahedron04, "../results/t36/", "Dir", axis_lim = (-1.5, 1.5))
Plot3D(tetrahedron05, "../results/t42/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube08A, "../results/t07/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube10D, "../results/t15/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube11C, "../results/t17/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube12B, "../results/t19/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube13, "../results/t33/", "Dir", axis_lim = (-1.5, 1.5))
#Plot3D(cube14, "../results/t34/", "Dir", axis_lim = (-1.5, 1.5))
